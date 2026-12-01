# Guion de Presentación Oral (Máximo 10 minutos)

**Proyecto Final — Aprendizaje Automático (IIMAS, UNAM)**  
**DiCo-NLI en español e inglés (SemEval-2027 Tarea 2)**  
**Integrantes:** Fernando Tapia Martínez · Alan Magno Martínez Muñoz · Adam Edmundo León Navarrete

> **Duración total:** ~10 min (~3 min 20 s por integrante), siguiendo el límite estricto de 10 minutos de la rúbrica.  
> **Base del guion:** Presentación del equipo (*DiCo-NLI en español e inglés (SemEval-2027 Tarea 2).pdf*, 14 diapositivas). Entre paréntesis se indica la equivalencia con `presentacion_oral.pdf` (10 diapositivas).

---

## Parte 1 — Fernando Tapia Martínez (~3 min 15 s)
**Cubre:** Contexto, problema, preguntas de investigación y EDA / limpieza.

### Diapos 1–2: Portada y tabla de contenido (~0:25) *(equiv. Diapo 1)*
Buenas tardes, profesora y compañeros. Somos Fernando, Alan y Adam, y les vamos a presentar nuestro proyecto final sobre la tarea DiCo-NLI de SemEval-2027, enfocada en inferencia textual con consistencia direccional en español e inglés. Vamos a cubrir el problema y la limpieza de datos, la metodología comparando modelos clásicos contra Transformers, los resultados principales y el análisis de errores.

### Diapos 3–4: La tarea DiCo-NLI y preguntas de investigación (~1:25) *(equiv. Diapo 2)*
La tarea consiste en clasificar pares ordenados de frases cortas, `text1` y `text2`, en cuatro clases: equivalencia, implicación hacia adelante, implicación hacia atrás y una clase negativa o de ruido llamada `NEGATIVE_OTHER`. Lo particular de DiCo-NLI es que cada par reversible se evalúa en las dos direcciones: si `text1` implica a `text2`, al voltear el par el modelo tiene que predecir implicación inversa; y si son equivalentes, debe mantener equivalencia.

Con esto nos planteamos cuatro preguntas: cuánto resuelven los modelos clásicos sobre rasgos léxicos, cuánto mejora el *fine-tuning* de BETO en español y BERT en inglés, si conviene más penalizar la inconsistencia durante el entrenamiento con pérdida KL o simplemente simetrizar en inferencia, y si los hallazgos se replican igual en los dos idiomas.

### Diapo 5: Descripción de los corpus y prevención de *data leakage* (~1:25) *(equiv. Diapos 2–3)*
Trabajamos con las dos pistas oficiales: Track 2 en español y Track 1 en inglés. Ambas arrancan con 3,042 instancias en entrenamiento y 660 en el conjunto `dev`, que reservamos estrictamente como prueba final. Las frases son cortas, alrededor de 3 palabras en promedio, y la clase negativa es la minoritaria con 16%.

En el análisis exploratorio detectamos dos riesgos fuertes de *data leakage*. Primero, `reverse_pair_id` solo viene vacío en la clase `NEGATIVE_OTHER`, y además los pares reversibles tienen dos filas por `pair_id` mientras los negativos tienen solo una; excluimos por completo esas columnas para no hacer trampa. Segundo, encontramos 7 pares cuyo texto aparecía tanto en entrenamiento como en `dev`, así que los eliminamos completos del entrenamiento, quedando 3,028 filas limpias en español y 3,029 en inglés. También vimos que casi el 70% de los pares de prueba no tienen inclusión léxica, que es donde realmente se necesita semántica. Con esto le paso la palabra a Alan.

---

## Parte 2 — Alan Magno Martínez Muñoz (~3 min 25 s)
**Cubre:** Métricas, preprocesamiento, modelos clásicos, Transformers y mecanismos de consistencia.

### Diapo 6: Métricas, preprocesamiento y modelos clásicos (~1:35) *(equiv. Diapo 4)*
Gracias, Fernando. Además de las métricas estándar de clasificación del curso (Accuracy, Precision, Recall, F1 macro y AUC-ROC), evaluamos con el scorer oficial de la tarea: Weighted F1 para calidad global, SoftCons para consistencia débil y HardCons, que exige acertar las dos direcciones del par y fue nuestro criterio principal de selección.

Para evitar fugas entre entrenamiento y validación usamos `StratifiedGroupKFold` agrupando por `pair_id` y estratificando por etiqueta, dejando 86% para ajuste y 14% para validación. Para los modelos clásicos construimos 26 rasgos numéricos (longitudes, índice de Jaccard, cobertura, inclusión, números y coincidencia de bordes) estandarizados con `StandardScaler` ajustado únicamente en entrenamiento, más una bolsa de palabras binaria con las palabras exclusivas de cada frase. Sobre este pipeline comparamos Regresión Logística L2, `HistGradientBoosting`, y en `proyecto_final.py` extendimos la comparativa con SVM con kernel RBF y Random Forest bajo exactamente la misma partición. En validación, entre los clásicos destacó Regresión Logística con `C = 3.0` más simetrización, y SVM-RBF mostró la menor brecha de sobreajuste entre entrenamiento y prueba.

### Diapo 7: Fine-tuning (BETO vs. BERT) y regularización E1–E4 (~1:50) *(equiv. Diapo 5)*
Después pasamos a modelos preentrenados: BETO para español y BERT-base-cased para inglés, ambos con 12 capas y afinados durante 3 épocas con AdamW, tasa de aprendizaje `5e-5` y 5 semillas distintas para medir estabilidad. Vale mencionar que antes probamos embeddings congelados de BETO con Regresión Logística y quedaron por debajo del baseline léxico, así que el ajuste fino completo resultó indispensable.

Sobre estos encoders comparamos cuatro configuraciones: E1 es el *fine-tuning* estándar; E2 toma las probabilidades de E1 y aplica simetrización en inferencia, es decir, promedia la predicción de un par con la versión invertida de su par reverso sin reentrenar; E3 agrega en el entrenamiento una pérdida de divergencia KL simétrica con `λ = 0.5` para forzar consistencia desde la función objetivo; y E4 combina ambos mecanismos. Ahora Adam les muestra los resultados y el análisis de errores.

---

## Parte 3 — Adam Edmundo León Navarrete (~3 min 20 s)
**Cubre:** Resultados comparativos, ganancia semántica, matrices de confusión, errores y conclusiones.

### Diapos 8–9: Resultados principales en `dev` y bootstrap (~1:20) *(equiv. Diapos 6 y 8)*
Gracias, Alan. En la evaluación final sobre `dev`, el patrón es muy claro en los dos idiomas: E2 (encoder más simetrización) gana de forma consistente. En español alcanza 0.745 de Weighted F1, 0.916 de AUC-ROC y 0.783 de HardCons; esto representa casi 10 puntos más de F1 y 7.5 más de HardCons frente al baseline clásico. En inglés el salto es prácticamente paralelo: 0.719 de Weighted F1, 0.901 de AUC-ROC y 0.765 de HardCons. Todas estas diferencias son estadísticamente significativas mediante bootstrap pareado al 95%.

Lo más interesante al comparar mecanismos de consistencia es que la simetrización en inferencia aporta casi toda la ganancia en HardCons (+0.056 en español y +0.063 en inglés) sin afectar F1, mientras que la pérdida KL en E3 y E4 no aporta en español y en inglés incluso aumenta la varianza entre semillas y baja el promedio.

### Diapos 10–12: Ganancia semántica, matrices de confusión y errores (~1:15) *(equiv. Diapos 7 y 9)*
¿De dónde viene exactamente la ventaja de E2? Cuando hay inclusión léxica, los modelos clásicos ya rondan 85–89% de exactitud; la diferencia real aparece en los pares sin inclusión léxica, donde E2 sube 12.6 puntos en español y 12.0 puntos en inglés.

En las matrices de confusión vemos que las inversiones puras de dirección (`FORWARD` contra `BACKWARD`) son casi nulas: apenas 2 de 165 errores estables en español y 4 de 179 en inglés. El cuello de botella se concentra en `NEGATIVE_OTHER` y en la frontera con `EQUIVALENCE`, sobre todo en inglés donde BERT confunde varios pares equivalentes con negativos. Además, probamos en validación reducir varianza con un ensamble de semillas y calibrar el umbral de la clase negativa por validación cruzada anidada, y ninguno dio mejora significativa; eso nos indica que el techo ahí es ruido de etiquetas y error irreducible, no descalibración.

### Diapos 13–14: Conclusiones y cierre (~0:45) *(equiv. Diapo 10)*
Para cerrar, confirmamos que los hallazgos generalizan entre español e inglés: una limpieza cuidadosa evita fugas graves, los modelos clásicos son una buena línea base rápida en CPU, y el ajuste fino de BETO o BERT combinado con simetrización en inferencia domina tanto en desempeño predictivo como en consistencia direccional. Como limitaciones, la simetrización requiere agrupar por `pair_id` en inferencia y el entrenamiento requiere GPU o MPS; como trabajo futuro proponemos probar encoders más fuertes como DeBERTa-v3 o XLM-RoBERTa, técnicas como *Focal Loss* para la clase negativa y destilación para acelerar inferencia en CPU. Muchas gracias, quedamos atentos a sus preguntas.

---

## Preguntas frecuentes rápidas (para la ronda de preguntas)
- **¿Por qué no incluyeron `reverse_pair_id` si mejoraba el F1?** Porque es nulo exactamente en 100% de `NEGATIVE_OTHER`; usarlo sería *data leakage* trivial y no reflejaría capacidad real sobre texto.
- **¿La simetrización cuenta como *data leakage*?** No usa etiquetas ni información del conjunto de entrenamiento; solo aplica una restricción lógica conocida entre las dos direcciones del mismo par en inferencia, y se declara explícitamente en el protocolo.
- **¿Por qué SVM-RBF tuvo menos sobreajuste que Random Forest o LR?** Porque trabaja sobre un espacio compacto de 26 rasgos estandarizados con regularización de margen máximo (`C = 1.0`), mientras que LR con BoW (~1,000 columnas) y árboles profundos memorizan vocabulario específico del entrenamiento.
- **¿Por qué falló la pérdida KL en inglés?** Con `lr = 5e-5` y `λ = 0.5` desestabilizó la optimización en algunas semillas (la desviación estándar en WF1 subió de 0.020 a 0.059); probablemente requeriría un `λ` menor o un *learning rate* más conservador.
