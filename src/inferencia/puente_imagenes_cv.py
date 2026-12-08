"""Puente de inferencia visual (OpenCV + MobileNetV3-Large + RedImagenConvolucionalGMU + GBDT)."""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import numpy as np
import torch

from src.modelos.calibracion_y_ensamble import aplicar_temperatura
from src.modelos.red_imagenes_pytorch import (
    CANALES_MAPA_ESPACIAL,
    ExtractorVisualCongelado,
    RedImagenConvolucionalGMU,
)
from src.preprocesamiento.preparador_imagenes_extremos_gpu import (
    COLUMNAS_ACCIONABLES_IMAGEN,
    COLUMNAS_VISUALES_19,
    DIR_OPT_GPU,
    extraer_19_features_y_phash,
)

PLATAFORMAS_IMAGEN = ("youtube", "tiktok", "instagram", "multired")


RESPALDO_VISUAL_INSTAGRAM = ("multired", "tiktok", "youtube")


def _archivos_modelo_disponibles(plataforma: str, ruta_base: Path) -> bool:
    ruta_pesos = ruta_base / "imagenes"
    archivos = (
        ruta_base / f"quantile_imagenes_{plataforma}.joblib",
        ruta_pesos / f"ensamble_{plataforma}_imagenes.joblib",
        ruta_pesos / f"pca_emb_{plataforma}_imagenes.joblib",
        ruta_pesos / f"red_pytorch_{plataforma}_imagenes.pt",
    )
    return all(archivo.is_file() for archivo in archivos)


def modelos_imagen_disponibles(plataforma: str, dir_modelos: Path = DIR_OPT_GPU) -> bool:
    plat = str(plataforma).strip().lower()
    if plat not in PLATAFORMAS_IMAGEN:
        return False
    ruta_base = Path(dir_modelos)
    if plat == "instagram":
        return any(_archivos_modelo_disponibles(respaldo, ruta_base) for respaldo in RESPALDO_VISUAL_INSTAGRAM)
    return _archivos_modelo_disponibles(plat, ruta_base)


def _leer_bytes_imagen(imagen: str | Path | bytes) -> bytes:
    if isinstance(imagen, (bytes, bytearray)):
        return bytes(imagen)
    ruta = Path(imagen)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontro la imagen en {ruta}.")
    return ruta.read_bytes()


class EvaluadorImagenCV:
    """Gestiona la carga perezosa de la rama visual y su inferencia calibrada.

    El modelo sintetico instagram_imagenes (emparejado por image_grade) queda
    retirado; las consultas de instagram se enrutan hacia multired_imagenes (o
    respaldo real disponible) hasta entrenar el modelo SigLIP dedicado.
    """

    def __init__(self, dir_modelos: Path = DIR_OPT_GPU) -> None:
        self.dir_modelos = Path(dir_modelos)
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._extractor: ExtractorVisualCongelado | None = None
        self._paquetes: dict[str, dict[str, object]] = {}

    def _obtener_extractor(self, proy_espacial: torch.Tensor | None = None) -> ExtractorVisualCongelado:
        if self._extractor is None:
            self._extractor = ExtractorVisualCongelado(
                dispositivo=self.dispositivo,
                proy_espacial=proy_espacial,
            )
        elif proy_espacial is not None:
            self._extractor.cargar_proy_espacial(proy_espacial)
        return self._extractor

    def _cargar_plataforma(self, plataforma: str) -> dict[str, object]:
        plat = str(plataforma).strip().lower()
        if plat not in PLATAFORMAS_IMAGEN:
            raise ValueError(f"Plataforma visual no soportada: {plataforma}. Usa {PLATAFORMAS_IMAGEN}.")
        if plat == "instagram":
            plat = self._resolver_plataforma(plat)
        if plat in self._paquetes:
            return self._paquetes[plat]

        nombre_ds = f"{plat}_imagenes"
        dir_pesos = self.dir_modelos / "imagenes"
        paquete_q = joblib.load(self.dir_modelos / f"quantile_imagenes_{plat}.joblib")
        ensamble = joblib.load(dir_pesos / f"ensamble_{nombre_ds}.joblib")
        pca = joblib.load(dir_pesos / f"pca_emb_{nombre_ds}.joblib")
        ckpt = torch.load(
            dir_pesos / f"red_pytorch_{nombre_ds}.pt",
            map_location=self.dispositivo,
            weights_only=False,
        )

        n_vis = int(ckpt.get("n_vis", len(COLUMNAS_VISUALES_19)))
        canales = int(ckpt.get("canales_mapa", CANALES_MAPA_ESPACIAL))
        modelos_pt: list[RedImagenConvolucionalGMU] = []
        for estado in ckpt["state_dicts"]:
            red = RedImagenConvolucionalGMU(n_vis=n_vis, canales_mapa=canales).to(self.dispositivo)
            red.load_state_dict(estado)
            red.eval()
            modelos_pt.append(red)

        paquete = {
            "dataset": nombre_ds,
            "quantile": paquete_q,
            "ensamble": ensamble,
            "pca": pca,
            "modelos_pt": modelos_pt,
            "temperatura": float(ckpt.get("temperatura", ensamble.get("temperatura_pytorch", 1.0))),
            "usa_emb_global": bool(ckpt.get("usa_emb_global", False)),
            "emb_mean": ckpt.get("emb_mean"),
            "emb_std": ckpt.get("emb_std"),
            "proy_espacial": ckpt.get("proy_espacial"),
        }
        self._paquetes[plat] = paquete
        return paquete

    def _resolver_plataforma(self, plataforma: str, solo_auditoria: bool = False) -> str:
        del solo_auditoria
        plat = str(plataforma).strip().lower()
        if plat == "instagram":
            for respaldo in RESPALDO_VISUAL_INSTAGRAM:
                if _archivos_modelo_disponibles(respaldo, self.dir_modelos):
                    return respaldo
            raise FileNotFoundError(
                "No hay modelo visual real disponible (multired, tiktok o youtube) para enrutar instagram."
            )
        return plat

    def predecir(
        self,
        imagen: str | Path | bytes,
        plataforma: str = "youtube",
        solo_auditoria: bool = False,
    ) -> dict[str, object]:
        plat = str(plataforma).strip().lower()
        plat_modelo = self._resolver_plataforma(plat, solo_auditoria=solo_auditoria)
        paquete = self._cargar_plataforma(plat_modelo)

        datos_bytes = _leer_bytes_imagen(imagen)
        extraido = extraer_19_features_y_phash(datos_bytes)
        if extraido is None:
            raise ValueError("No fue posible decodificar la imagen ni extraer sus 19 variables visuales.")
        feats_19, img_224, phash = extraido

        paquete_q: dict[str, object] = paquete["quantile"]  # type: ignore[assignment]
        cols_q: list[str] = list(paquete_q["columnas"])  # type: ignore[index]
        lim_inf: dict[str, float] = paquete_q["limites_inf"]  # type: ignore[index]
        lim_sup: dict[str, float] = paquete_q["limites_sup"]  # type: ignore[index]

        vector_w = np.array(
            [
                [
                    float(np.clip(feats_19.get(c, 0.0), float(lim_inf[c]), float(lim_sup[c])))
                    for c in cols_q
                ]
            ],
            dtype=np.float64,
        )
        x_tab_np = paquete_q["transformador"].transform(vector_w).astype(np.float32)  # type: ignore[attr-defined]

        proy_ckpt = paquete.get("proy_espacial")
        extractor = self._obtener_extractor(
            proy_espacial=proy_ckpt if isinstance(proy_ckpt, torch.Tensor) else None
        )
        mapa_32, emb_960 = extractor.extraer_imagen_bgr(img_224)
        mapa_t = torch.from_numpy(mapa_32.astype(np.float32)[None, ...]).to(self.dispositivo)
        x_tab_t = torch.from_numpy(x_tab_np).to(self.dispositivo)

        emb_norm_t: torch.Tensor | None = None
        if paquete["usa_emb_global"] and paquete["emb_mean"] is not None and paquete["emb_std"] is not None:
            emb_mean = np.asarray(paquete["emb_mean"], dtype=np.float32)
            emb_std = np.asarray(paquete["emb_std"], dtype=np.float32)
            emb_norm = ((emb_960.astype(np.float32) - emb_mean) / emb_std)[None, ...]
            emb_norm_t = torch.from_numpy(emb_norm).to(self.dispositivo)

        logits_lista: list[np.ndarray] = []
        with torch.inference_mode():
            for red in paquete["modelos_pt"]:  # type: ignore[attr-defined]
                out = red(mapa_t, x_tab_t, emb_norm_t)
                logits_lista.append(out.detach().cpu().numpy())

        logits_medios = np.mean(logits_lista, axis=0)
        p_pt = float(aplicar_temperatura(logits_medios, float(paquete["temperatura"]))[0])  # type: ignore[arg-type]

        ensamble: dict[str, object] = paquete["ensamble"]  # type: ignore[assignment]
        n_pca = int(ensamble.get("n_pca", 0))  # type: ignore[arg-type]
        pca = paquete["pca"]
        if n_pca > 0 and pca is not None:
            emb_pca = pca.transform(emb_960.astype(np.float32)[None, ...]).astype(np.float32)  # type: ignore[attr-defined]
            x_gbdt = np.hstack([x_tab_np, emb_pca])
        else:
            x_gbdt = x_tab_np

        p_xgb_raw = ensamble["xgb"].predict_proba(x_gbdt)[:, 1]  # type: ignore[attr-defined]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_lgbm_raw = ensamble["lgbm"].predict_proba(x_gbdt)[:, 1]  # type: ignore[attr-defined]
        p_cat_raw = ensamble["catboost"].predict_proba(x_gbdt)[:, 1]  # type: ignore[attr-defined]

        p_xgb = float(np.clip(ensamble["iso_xgb"].transform(p_xgb_raw)[0], 0.0, 1.0))  # type: ignore[attr-defined]
        p_lgbm = float(np.clip(ensamble["iso_lgbm"].transform(p_lgbm_raw)[0], 0.0, 1.0))  # type: ignore[attr-defined]
        p_cat = float(np.clip(ensamble["iso_cat"].transform(p_cat_raw)[0], 0.0, 1.0))  # type: ignore[attr-defined]

        pesos = ensamble["pesos"]  # type: ignore[index]
        prob = float(
            np.clip(
                float(pesos[0]) * p_pt
                + float(pesos[1]) * p_xgb
                + float(pesos[2]) * p_lgbm
                + float(pesos[3]) * p_cat,
                0.0,
                1.0,
            )
        )
        umbral_tau = float(ensamble.get("umbral_tau", 0.5))  # type: ignore[arg-type]
        variables_accionables = {
            col: round(float(feats_19[col]), 4) for col in COLUMNAS_ACCIONABLES_IMAGEN
        }

        return {
            "plataforma": plat,
            "dataset": paquete["dataset"],
            "probabilidad_imagen": round(prob, 6),
            "score_imagen": round(100.0 * prob, 1),
            "umbral_tau": round(umbral_tau, 4),
            "es_viral_predicho": bool(prob >= umbral_tau),
            "phash": phash,
            "caracteristicas": feats_19,
            "variables_accionables": variables_accionables,
        }


_EVALUADORES_CACHE: dict[Path, EvaluadorImagenCV] = {}


def predecir_imagen_cv(
    imagen: str | Path | bytes,
    plataforma: str = "youtube",
    dir_modelos: Path = DIR_OPT_GPU,
    solo_auditoria: bool = False,
) -> dict[str, object]:
    """Punto de entrada unificado para puntuar una portada o miniatura con el ensamble visual."""
    clave = Path(dir_modelos).resolve()
    evaluador = _EVALUADORES_CACHE.get(clave)
    if evaluador is None:
        evaluador = EvaluadorImagenCV(dir_modelos=clave)
        _EVALUADORES_CACHE[clave] = evaluador
    return evaluador.predecir(imagen=imagen, plataforma=plataforma, solo_auditoria=solo_auditoria)

