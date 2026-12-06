# Reporte de Auditoria Contrafactual Round-Trip

- Fecha de ejecucion: 2026-12-06T04:39:54Z
- Ollama activo durante la auditoria: True (modelo: llama3.2:3b)

## 1. Modalidad Texto (muestras reales de test con score < 50)

| Plataforma | Muestras | Mejora Baseline (%) | Delta Medio Baseline | Mejora Generate-and-Score (%) | Sin Retroceso (%) | Delta Medio Validado | Causas de Caida Detectadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| youtube | 5 | 80.0% | +19.10 | 100.0% | 100.0% | +29.56 | num_hashtags:exceso (1), num_caracteres:deficit (1), ratio_mayusculas:deficit (1), num_signos_pregunta:exceso (1), num_palabras:deficit (1), longitud_gancho_50:deficit (1) |
| tiktok | 5 | 60.0% | -4.30 | 80.0% | 80.0% | -0.52 | cambio_semantico_embedding (1), num_hashtags:exceso (1), num_palabras:exceso (1), num_caracteres:exceso (1), densidad_lexica:deficit (1), num_signos_pregunta:exceso (1) |
| instagram | 5 | 20.0% | -7.20 | 20.0% | 20.0% | -7.42 | num_hashtags:exceso (4), num_palabras:exceso (4), num_caracteres:exceso (4), densidad_lexica:deficit (4), num_signos_pregunta:exceso (4), ratio_mayusculas:exceso (2), num_signos_exclamacion:exceso (1) |

Global Texto: Baseline 53.3% mejora (delta medio +2.53) vs Bucle Generate-and-Score 66.7% mejora (delta medio +7.21).

## 2. Modalidad Audio (perturbaciones DSP reales)

| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |
| --- | ---: | ---: | ---: |
| recortar_silencio_inicial | 4 | 25.0% | -1.50 |
| normalizar_volumen_-7dB | 4 | 0.0% | -32.17 |
| sustituir_por_pista_viral | 4 | 0.0% | -54.53 |

## 3. Modalidad Imagen (perturbaciones OpenCV)

| Perturbacion | Experimentos | Tasa de Mejora (%) | Delta Medio |
| --- | ---: | ---: | ---: |
| contraste_brillo_clahe | 9 | 88.9% | +6.41 |
| nitidez_unsharp_mask | 9 | 33.3% | -0.59 |
| contraste_brillo_y_nitidez | 9 | 77.8% | +7.21 |
