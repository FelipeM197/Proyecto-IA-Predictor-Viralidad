# Auditoria Sim-to-Real del Agente RL Optimizador

Fecha de ejecucion: 2026-12-06 00:28:30

## Resumen Global

- Casos evaluados contra `MotorInferenciaMultimodal`: **30**
- Violaciones de Action Masking: **0**
- Coincidencia direccional Sim-to-Real: **50.0%**
- Porcentaje con mejora en predictor real: **50.0%**
- Delta promedio en simulador RL: **+32.21 pts**
- Delta promedio en predictor real: **+8.82 pts**

## Desglose por Plataforma

| Plataforma | Casos | Mejora Real (%) | Coincidencia Sim-to-Real (%) | Delta Sim Medio | Delta Real Medio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| youtube | 10 | 100.0% | 100.0% | +41.61 | +37.91 |
| tiktok | 10 | 0.0% | 0.0% | +27.59 | -11.82 |
| instagram | 10 | 50.0% | 50.0% | +27.42 | +0.37 |

## Muestra de Casos Auditados

| ID | Plataforma | Modalidades | Acciones RL | Score Real Antes -> Despues | Delta Real |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | youtube | imagen, texto | ajustar_hora_optima, mejorar_gancho_y_longitud_texto, subir_contraste_y_brillo_portada | 39.3 -> 76.4 | +37.10 |
| 2 | tiktok | imagen, texto | subir_contraste_y_brillo_portada, ajustar_hora_optima, mejorar_coherencia_visual | 58.0 -> 50.8 | -7.20 |
| 3 | instagram | texto | ajustar_hashtags_plataforma, ajustar_hora_optima, mejorar_gancho_y_longitud_texto | 30.9 -> 29.4 | -1.50 |
| 4 | youtube | imagen, texto | ajustar_hora_optima, mejorar_gancho_y_longitud_texto, subir_contraste_y_brillo_portada | 31.6 -> 72.9 | +41.30 |
| 5 | tiktok | imagen, texto | subir_contraste_y_brillo_portada, ajustar_hora_optima, mejorar_coherencia_visual | 52.9 -> 46.8 | -6.10 |
| 6 | instagram | texto | ajustar_hashtags_plataforma, ajustar_hora_optima, mejorar_gancho_y_longitud_texto | 25.7 -> 28.6 | +2.90 |
| 7 | youtube | imagen, texto | ajustar_hora_optima, mejorar_gancho_y_longitud_texto, subir_contraste_y_brillo_portada | 36.1 -> 76.9 | +40.80 |
| 8 | tiktok | imagen, texto | subir_contraste_y_brillo_portada, ajustar_hora_optima, mejorar_coherencia_visual | 52.2 -> 46.9 | -5.30 |
| 9 | instagram | texto | ajustar_hashtags_plataforma, ajustar_hora_optima, mejorar_gancho_y_longitud_texto | 28.1 -> 29.6 | +1.50 |
| 10 | youtube | imagen, texto | ajustar_hora_optima, mejorar_gancho_y_longitud_texto, subir_contraste_y_brillo_portada | 40.3 -> 77.3 | +37.00 |
| 11 | tiktok | imagen, texto | subir_contraste_y_brillo_portada, ajustar_hora_optima, mejorar_coherencia_visual | 54.9 -> 48.9 | -6.00 |
| 12 | instagram | imagen, texto | subir_contraste_y_brillo_portada, ajustar_hashtags_plataforma, ajustar_hora_optima | 39.0 -> 40.5 | +1.50 |
