# Reporte de Auditoria Contrafactual Round-Trip

- Fecha de ejecucion: 2026-12-09T04:57:33Z
- Ollama activo durante la auditoria: True (modelo: qwen3.5:4b)

## 1. Modalidad Texto (muestras reales de test con score < 50)

| Plataforma | Muestras | Mejora Baseline (%) | Delta Medio Baseline | Mejora Generate-and-Score (%) | Sin Retroceso (%) | Delta Medio Validado | Causas de Caida Detectadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| youtube | 8 | 75.0% | +6.36 | 100.0% | 100.0% | +7.09 | densidad_lexica:exceso (2), ratio_mayusculas:deficit (2), num_signos_pregunta:exceso (2), num_palabras:deficit (2), longitud_gancho_50:deficit (2), num_caracteres:deficit (1) |
| tiktok | 8 | 25.0% | -5.24 | 100.0% | 100.0% | +10.16 | cambio_semantico_embedding (6) |
| instagram | 8 | 25.0% | -3.84 | 75.0% | 100.0% | +2.65 | cambio_semantico_embedding (5), ratio_mayusculas:exceso (1), num_palabras:exceso (1) |

Global Texto: Baseline 41.7% mejora (delta medio -0.90) vs Bucle Generate-and-Score 91.7% mejora (Sin Retroceso 100.0%, delta medio +6.63).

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
