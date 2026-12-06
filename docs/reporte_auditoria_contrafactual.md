# Reporte de Auditoria Contrafactual Round-Trip

- Fecha de ejecucion: 2026-12-06T05:27:57Z
- Ollama activo durante la auditoria: True (modelo: llama3.2:3b)

## 1. Modalidad Texto (muestras reales de test con score < 50)

| Plataforma | Muestras | Mejora Baseline (%) | Delta Medio Baseline | Mejora Generate-and-Score (%) | Sin Retroceso (%) | Delta Medio Validado | Causas de Caida Detectadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| youtube | 2 | 50.0% | +13.75 | 50.0% | 50.0% | -4.95 | num_hashtags:exceso (1), num_caracteres:deficit (1), ratio_mayusculas:deficit (1), num_signos_pregunta:exceso (1), num_palabras:deficit (1), longitud_gancho_50:deficit (1) |
| tiktok | 2 | 50.0% | -11.30 | 50.0% | 50.0% | -10.55 | num_palabras:exceso (1), num_caracteres:exceso (1), densidad_lexica:deficit (1), num_signos_pregunta:exceso (1) |
| instagram | 2 | 0.0% | -12.75 | 50.0% | 50.0% | -2.05 | densidad_lexica:deficit (2), num_palabras:exceso (2), num_caracteres:exceso (2), ratio_mayusculas:exceso (1), num_signos_pregunta:exceso (1) |

Global Texto: Baseline 33.3% mejora (delta medio -3.43) vs Bucle Generate-and-Score 50.0% mejora (delta medio -5.85).

## 2. Modalidad Audio (perturbaciones DSP reales)

| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |
| --- | ---: | ---: | ---: |
| recortar_silencio_inicial | 5 | 60.0% | +6.54 |
| normalizar_volumen_-7dB | 5 | 100.0% | +7.50 |
| sustituir_por_pista_viral | 5 | 100.0% | +9.46 |

## 3. Modalidad Imagen (perturbaciones OpenCV)

| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |
| --- | ---: | ---: | ---: |
| contraste_brillo_clahe | 9 | 88.9% | +6.41 |
| nitidez_unsharp_mask | 9 | 33.3% | -0.59 |
| contraste_brillo_y_nitidez | 9 | 77.8% | +7.21 |
