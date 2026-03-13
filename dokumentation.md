<!-- vscode-markdown-toc -->
* 1. [Aufbau des Codes/Funktionsweise](#AufbaudesCodesFunktionsweise)
	* 1.1. [COIN-Modell: Generative Hauptschleife und Vorhersage-Phase](#COIN-Modell:GenerativeHauptschleifeundVorhersage-Phase)
	* 1.2. [1. Ablaufübersicht](#Ablaufbersicht)
	* 1.3. [2. Generative Hauptschleife (`coin_generative_main_loop`)](#GenerativeHauptschleifecoin_generative_main_loop)
		* 1.3.1. [2.1 Initialisierung](#Initialisierung)
		* 1.3.2. [2.2 Prediction (Vorhersage)](#PredictionVorhersage)
		* 1.3.3. [2.3 Inference / Particle-Filter-Schritt](#InferenceParticle-Filter-Schritt)
		* 1.3.4. [2.4 Correction (Korrektur der Zustände)](#CorrectionKorrekturderZustnde)
		* 1.3.5. [2.5 Learning (Parameterlernen)](#LearningParameterlernen)
		* 1.3.6. [2.6 Logging / Speicherung](#LoggingSpeicherung)
	* 1.4. [3.1 `predict_context(self, coin_state)`](#predict_contextselfcoin_state)
	* 1.5. [ Block A — Stationary-Trials: Prior auf stationär setzen](#BlockAStationary-Trials:Prioraufstationrsetzen)
		* 1.5.1. [Block B — Normalfall: Prior via Transition aus letztem Kontext](#BlockBNormalfall:PriorviaTransitionausletztemKontext)
		* 1.5.2. [Block C — Cue-Likelihood (optional) und Posterior Predictive](#BlockCCue-LikelihoodoptionalundPosteriorPredictive)
		* 1.5.3. [Block D — Optionales Logging in `self.store`](#BlockDOptionalesLogginginself.store)
	* 1.6. [3.2 `predict_states(self, coin_state)`](#predict_statesselfcoin_state)
		* 1.6.1. [Block A — Zustandspropagation (Equation 3 im Kommentar)](#BlockAZustandspropagationEquation3imKommentar)
		* 1.6.2. [Block B — Initialisierung “neuer” Kontexte (novel states)](#BlockBInitialisierungneuerKontextenovelstates)
		* 1.6.3. [Block C — Marginalisierte Vorhersage über Kontexte und Particles](#BlockCMarginalisierteVorhersageberKontexteundParticles)
		* 1.6.4. [Block D — Optionales Logging: `explicit` und `state_given_cstar3`](#BlockDOptionalesLogging:explicitundstate_given_cstar3)
	* 1.7. [3.3 `predict_state_feedback(self, coin_state)`](#predict_state_feedbackselfcoin_state)
		* 1.7.1. [Block A — Feedback-Mean (ggf. Bias)](#BlockAFeedback-Meanggf.Bias)
		* 1.7.2. [Block B — Feedback-Varianz (State-Var + Observation noise + Bias-Prior)](#BlockBFeedback-VarianzState-VarObservationnoiseBias-Prior)
		* 1.7.3. [Block C — Marginalisierung vorbereiten](#BlockCMarginalisierungvorbereiten)
		* 1.7.4. [Block D — Motor Output (Kontextmix)](#BlockDMotorOutputKontextmix)
		* 1.7.5. [Block E — Beobachtung/Szene erzeugen (Simulation)](#BlockEBeobachtungSzeneerzeugenSimulation)
		* 1.7.6. [Block F — Prediction Error (broadcast über Kontext/Particle)](#BlockFPredictionErrorbroadcastberKontextParticle)
		* 1.7.7. [4. Zusammenfassung](#Zusammenfassung)
	* 1.8. [Erweiterung: `simulate_coin` – Simulations-Wrapper und Run-Level-Filter](#Erweiterung:simulate_coinSimulations-WrapperundRun-Level-Filter)
		* 1.8.1. [1. Initialisierung](#Initialisierung-1)
		* 1.8.2. [2. Fall A: Keine Adaptationsdaten](#FallA:KeineAdaptationsdaten)
		* 1.8.3. [3. Fall B: Adaptation vorhanden (Run-Level Particle Filter)](#FallB:AdaptationvorhandenRun-LevelParticleFilter)
		* 1.8.4. [4. Simulation nach letztem Messpunkt](#SimulationnachletztemMesspunkt)
		* 1.8.5. [5. Rückgabeformat](#Rckgabeformat)
		* 1.8.6. [6. Gesamteinordnung](#Gesamteinordnung)
* 2. [Theorie: Ursprüngliches Cue-Modell im COIN](#Theorie:UrsprnglichesCue-ModellimCOIN)
	* 2.1. [1. Kontext als latente Markov-Variable](#KontextalslatenteMarkov-Variable)
	* 2.2. [2. Übergänge zwischen Kontexten (Markov Chain)](#bergngezwischenKontextenMarkovChain)
	* 2.3. [3. Cue-Modell im ursprünglichen COIN](#Cue-ModellimursprnglichenCOIN)
	* 2.4. [4. Kontextvorhersage mit Cue](#KontextvorhersagemitCue)
* 3. [Theorie: Erweiterung auf zwei Cue-Kanäle](#Theorie:ErweiterungaufzweiCue-Kanle)
	* 3.1. [1. Motivation](#Motivation)
	* 3.2. [2. Modellannahme: Bedingte Unabhängigkeit](#Modellannahme:BedingteUnabhngigkeit)
	* 3.3. [3. Alternative (nicht gewählt): Joint-Cue](#Alternativenichtgewhlt:Joint-Cue)
	* 3.4. [4. Theoretische Stellen der Modifikation](#TheoretischeStellenderModifikation)
		* 3.4.1. [(1) Cue-Emissionen](#1Cue-Emissionen)
		* 3.4.2. [(2) Kontextvorhersage](#2Kontextvorhersage)
		* 3.4.3. [(3) Resampling-Konsistenz](#3Resampling-Konsistenz)
	* 3.5. [5. Interpretation der Erweiterung](#InterpretationderErweiterung)
* 4. [Formale generative Spezifikation des erweiterten COIN-Modells](#FormalegenerativeSpezifikationdeserweitertenCOIN-Modells)
	* 4.1. [1. Überblick](#berblick)
	* 4.2. [2. Globale Priors](#GlobalePriors)
		* 4.2.1. [2.1 Globaler Kontextprozess](#GlobalerKontextprozess)
		* 4.2.2. [2.2 Kontextspezifische Übergangsverteilungen](#Kontextspezifischebergangsverteilungen)
		* 4.2.3. [2.3 Cue-Basisverteilungen (zwei Kanäle)](#Cue-BasisverteilungenzweiKanle)
		* 4.2.4. [2.4 Zustandsdynamik pro Kontext](#ZustandsdynamikproKontext)
	* 4.3. [3. Generativer Prozess pro Trial](#GenerativerProzessproTrial)
		* 4.3.1. [3.1 Kontext](#Kontext)
		* 4.3.2. [3.2 Zustand](#Zustand)
		* 4.3.3. [3.3 Cues (faktorisierte Emission)](#CuesfaktorisierteEmission)
		* 4.3.4. [3.4 Feedback](#Feedback)
	* 4.4. [4. Vollständige Faktorisierung](#VollstndigeFaktorisierung)
	* 4.5. [5. Inferenzstruktur](#Inferenzstruktur)
	* 4.6. [6. Theoretische Einordnung der 2-Cue-Erweiterung](#TheoretischeEinordnungder2-Cue-Erweiterung)
	* 4.7. [7. Interpretation für die Studie](#InterpretationfrdieStudie)
* 5. [Zusammenfassend](#Zusammenfassend)
	* 5.1. [1) Einfache “Pipeline”](#EinfachePipeline)
	* 5.2. [2) Modell-Pipeline (generativer Blick: “wie die Daten entstehen”)](#Modell-PipelinegenerativerBlick:wiedieDatenentstehen)
	* 5.3. [3) Algorithmus-Pipeline (Code / Inferenz: “was pro Trial passiert”)](#Algorithmus-PipelineCodeInferenz:wasproTrialpassiert)
		* 5.3.1. [Trial-Schleife in `coin_generative_main_loop`](#Trial-Schleifeincoin_generative_main_loop)
	* 5.4. [4) “Warum Dirichlet Process / Chinese Restaurant (Franchise)?” – Kurz-Erklärung passend zur Pipeline](#WarumDirichletProcessChineseRestaurantFranchiseKurz-ErklrungpassendzurPipeline)
	* 5.5. [5) Deine Erweiterung: was ändert sich *wirklich* in der Pipeline?](#DeineErweiterung:wasndertsichwirklichinderPipeline)
		* 5.5.1. [Unverändert](#Unverndert)
		* 5.5.2. [Geändert (nur Emissionsblock der Cues + Kontextvorhersage)](#GendertnurEmissionsblockderCuesKontextvorhersage)
	* 5.6. [6) minimal text](#minimaltext)
* 6. [Plots Möglichkeiten](#PlotsMglichkeiten)
	* 6.1. [1. Kontextwahrscheinlichkeiten](#Kontextwahrscheinlichkeiten)
		* 6.1.1. [`plot_predicted_probabilities`](#plot_predicted_probabilities)
		* 6.1.2. [`plot_responsibilities`](#plot_responsibilities)
		* 6.1.3. [`plot_stationary_probabilities`](#plot_stationary_probabilities)
		* 6.1.4. [`plot_global_transition_probabilities`](#plot_global_transition_probabilities)
		* 6.1.5. [`plot_local_transition_probabilities`](#plot_local_transition_probabilities)
		* 6.1.6. [`plot_global_cue_probabilities`](#plot_global_cue_probabilities)
		* 6.1.7. [`plot_local_cue_probabilities`](#plot_local_cue_probabilities)
	* 6.2. [2. Zustandsschätzung (State Dynamics)](#ZustandsschtzungStateDynamics)
		* 6.2.1. [`plot_state_given_context`](#plot_state_given_context)
		* 6.2.2. [`plot_state`](#plot_state)
		* 6.2.3. [`plot_average_state`](#plot_average_state)
		* 6.2.4. [`plot_state_feedback`](#plot_state_feedback)
	* 6.3. [3. Kontextparameter (Retention, Drift, Bias)](#KontextparameterRetentionDriftBias)
		* 6.3.1. [`plot_retention_given_context`](#plot_retention_given_context)
		* 6.3.2. [`plot_drift_given_context`](#plot_drift_given_context)
		* 6.3.3. [`plot_bias_given_context`](#plot_bias_given_context)
		* 6.3.4. [`plot_bias`](#plot_bias)
		* 6.3.5. [`plot_average_bias`](#plot_average_bias)
	* 6.4. [4. Explizite vs. Implizite Komponente](#Explizitevs.ImpliziteKomponente)
		* 6.4.1. [`plot_explicit_component`](#plot_explicit_component)
		* 6.4.2. [`plot_implicit_component`](#plot_implicit_component)
	* 6.5. [5. Kalman Gain](#KalmanGain)
		* 6.5.1. [`plot_Kalman_gain_given_context` (implizit über cstar Varianten)](#plot_Kalman_gain_given_contextimplizitbercstarVarianten)
	* 6.6. [6. c* Varianten (wichtig)](#cVariantenwichtig)
		* 6.6.1. [`plot_state_given_cstar1`](#plot_state_given_cstar1)
		* 6.6.2. [`plot_Kalman_gain_given_cstar1`](#plot_Kalman_gain_given_cstar1)
		* 6.6.3. [`plot_predicted_probability_cstar1`](#plot_predicted_probability_cstar1)
		* 6.6.4. [`plot_state_given_cstar2`](#plot_state_given_cstar2)
		* 6.6.5. [`plot_Kalman_gain_given_cstar2`](#plot_Kalman_gain_given_cstar2)
		* 6.6.6. [`plot_predicted_probability_cstar3`](#plot_predicted_probability_cstar3)
		* 6.6.7. [`plot_state_given_cstar3`](#plot_state_given_cstar3)
	* 6.7. [Zusammenfassung nach Modell-Ebene](#ZusammenfassungnachModell-Ebene)

<!-- vscode-markdown-toc-config
	numbering=true
	autoSave=true
	/vscode-markdown-toc-config -->
<!-- /vscode-markdown-toc -->

# Studienprojekt
`Author: Nicolas Iseli`

Es wird die Anpassungen des Codes ‘coin.py’ hier dokumentiert sowie deren Überlegungen festgehalten für eine späteres Nachvollziehen und Reproduzierbarkeit. Der Orginalecode kann auf dem Github Repro (https://github.com/changmin-yu/COIN_Python) gefunden werden. Die Matlab version ist hier auffindbar (https://github.com/jamesheald/COIN).

Die Vorgenommen änderungen werden vorläufig hier in diesem Readme festgehalten. 





##  1. <a name='AufbaudesCodesFunktionsweise'></a>Aufbau des Codes/Funktionsweise 

###  1.1. <a name='COIN-Modell:GenerativeHauptschleifeundVorhersage-Phase'></a>COIN-Modell: Generative Hauptschleife und Vorhersage-Phase

Dieser Abschnitt dokumentiert den Ablauf der Funktion `coin_generative_main_loop` sowie die zugehörigen Prädiktionsfunktionen. Der Code implementiert den Kernzyklus des **COIN-Modells (Contextual Inference)**: Kontextinferenz → Zustandsvorhersage → Abgleich mit Beobachtung → Aktualisierung/Lernen → Logging.


###  1.2. <a name='Ablaufbersicht'></a>1. Ablaufübersicht

**Ziel:** Für jeden Trial werden (a) Kontextwahrscheinlichkeiten, (b) Zustandsverteilungen und (c) erwartetes Feedback berechnet, anschließend anhand der beobachteten Daten korrigiert und schließlich für zukünftige Trials gelernt.

**Sequenz pro Trial (vereinfacht):**

1. Initialisierung (optional)
2. **Prediction:** `predict_context` → `predict_states` → `predict_state_feedback`
3. **Inference/Filtering:** `resample_particles` → `sample_context`
4. **Correction (Update):** `update_belief_about_states` → `sample_states`
5. **Learning:** `update_sufficient_statistics_for_parameters` → `sample_parameters`
6. **Logging:** `store_variables`



###  1.3. <a name='GenerativeHauptschleifecoin_generative_main_loop'></a>2. Generative Hauptschleife (`coin_generative_main_loop`)

####  1.3.1. <a name='Initialisierung'></a>2.1 Initialisierung

```python
if trials[0] == 0:
    coin_state = self.initialise_coin()
for trial in trials:
    coin_state["trial"] = trial
```

* **Zweck:** Setzt den Modellzustand zurück, wenn der erste Trial bei 0 startet.
* **Effekt:** `coin_state` wird initialisiert und pro Trial um die aktuelle Trial-Nummer ergänzt.

---

####  1.3.2. <a name='PredictionVorhersage'></a>2.2 Prediction (Vorhersage)

```python
coin_state = self.predict_context(coin_state)
coin_state = self.predict_states(coin_state)
coin_state = self.predict_state_feedback(coin_state)
```

* **`predict_context`:** berechnet die posterioren Kontextwahrscheinlichkeiten (Prior aus Übergängen, ggf. modifiziert durch Cues).
* **`predict_states`:** führt das Kalman-“Time Update” für die Zustände je Kontext/Particle aus.
* **`predict_state_feedback`:** leitet erwartetes sensorisches Feedback und die erwartete Motor-Ausgabe ab; berechnet Vorhersagefehler nach Simulation/Beobachtung.

---

####  1.3.3. <a name='InferenceParticle-Filter-Schritt'></a>2.3 Inference / Particle-Filter-Schritt

```python
coin_state = self.resample_particles(coin_state)
coin_state = self.sample_context(coin_state)
```

* **`resample_particles`:** verwirft Hypothesen mit geringer Evidenz und dupliziert wahrscheinliche Particles (Standard-Resampling im Particle Filter).
* **`sample_context`:** zieht einen konkreten Kontext (für diesen Simulationsschritt) gemäß der berechneten Kontextverteilung.

---

####  1.3.4. <a name='CorrectionKorrekturderZustnde'></a>2.4 Correction (Korrektur der Zustände)

```python
coin_state = self.update_belief_about_states(coin_state)
coin_state = self.sample_states(coin_state)
```

* **`update_belief_about_states`:** Kalman-“Measurement Update”: kombiniert Vorhersage und beobachtetes Feedback (inkl. Messrauschen) und aktualisiert Mittelwerte/Varianzen.
* **`sample_states`:** zieht einen Zustandswert aus der aktualisierten Zustandsverteilung.

---

####  1.3.5. <a name='LearningParameterlernen'></a>2.5 Learning (Parameterlernen)

```python
coin_state = self.update_sufficient_statistics_for_parameters(coin_state)
coin_state = self.sample_parameters(coin_state)
```

* **`update_sufficient_statistics_for_parameters`:** aktualisiert hinreichende Statistiken (Gedächtnis/Parameterposterior) je Kontext.
* **`sample_parameters`:** aktualisiert bzw. zieht Modellparameter (z. B. Drift/Retention, Kontext-spezifische Parameter) für die folgenden Trials.

---

####  1.3.6. <a name='LoggingSpeicherung'></a>2.6 Logging / Speicherung

```python
coin_state = self.store_variables(coin_state)
```

* **Zweck:** schreibt relevante Zwischen- und Endgrößen (z. B. Kontextwahrscheinlichkeiten, Vorhersagefehler, Zustände, Kalman-Gewinne) in Log-/History-Strukturen für Auswertung und Visualisierung.
* **Hinweis:** reines Logging; sollte den Lern-/Inferenzpfad nicht beeinflussen.


###  1.4. <a name='predict_contextselfcoin_state'></a>3.1 `predict_context(self, coin_state)`

**Zweck (im Code):** Berechnet für jeden Particle eine Kontextverteilung

* `prior_probabilities` (nur Übergänge)
* optional `cue_probabilities` (Hinweise)
* daraus `predicted_probabilities` (Prior × Cue, normiert)

###  1.5. <a name='BlockAStationary-Trials:Prioraufstationrsetzen'></a> Block A — Stationary-Trials: Prior auf stationär setzen

```python
if coin_state["trial"] in self.stationary_trials:
    for p in range(self.particles):
        C = np.sum(coin_state["local_transition_matrix"][:, 0, p] > 0)
        transmat = coin_state["local_transition_matrix"][:C, :C, p]
        coin_state["prior_probabilities"][:C, p] = stationary_distribution(transmat)
```

**Was bedeutet das konkret:**

* In bestimmten Trials wird der Kontext-“Gedächtniszustand” **nicht aus dem vorherigen Kontext fortgeschrieben**, sondern auf die **stationäre Verteilung** des Übergangsmodells gesetzt.
* Pro Particle `p`:

  * `C`: Anzahl “aktiver” Kontexte für diesen Particle (aus der Transition-Matrix abgeleitet; hier heuristisch via `[:,0,p] > 0`).
  * `transmat`: Übergangsmatrix auf diese `C` Kontexte beschnitten.
  * `prior_probabilities[:C, p]`: stationäre Verteilung dieser `transmat`.

**Shapes/Indizes:**

* `local_transition_matrix`: typ. `(max_contexts+1, max_contexts+1, particles)`
* `prior_probabilities`: `(max_contexts+1, particles)`
* Es werden nur die ersten `C` Kontexte befüllt.

---

####  1.5.1. <a name='BlockBNormalfall:PriorviaTransitionausletztemKontext'></a>Block B — Normalfall: Prior via Transition aus letztem Kontext

```python
else:
    inds_1 = np.tile(coin_state["context"][None], (self.max_contexts+1, 1)) - 1
    inds_2 = np.tile(np.arange(self.max_contexts+1)[None], (self.particles, 1)).T
    inds_3 = np.tile(np.arange(self.particles)[None], (self.max_contexts+1, 1))
```

**Bedeutung der Indexkonstruktion:**

* Ziel ist: Für **jeden Particle** `j` und **jeden möglichen Zielkontext** `i` den Wert
  `local_transition_matrix[prev_context, i, j]` zu holen.
* `coin_state["context"]` enthält den *aktuellen/letzten* Kontext pro Particle (meist 1-basiert).
  `-1` macht daraus 0-basierten Index in der Matrix.

**Interpretation:**

* `inds_1[i, j]` = “von welchem Kontext komme ich?” (pro Particle)
* `inds_2[i, j]` = “in welchen Kontext i transitioniere ich?”
* `inds_3[i, j]` = “welcher Particle j?”

Dann:

```python
if self.simple_sampling:
    coin_state["prior_probabilities"] = coin_state["local_transition_matrix"][inds_1, inds_2, inds_3].reshape(
        self.max_contexts+1, self.particles
    )
```

**Bedeutung:**

* Vektorisierter Zugriff: füllt `prior_probabilities[i, j]` mit `P(c_t=i | c_{t-1}=context_j)`.

Fallback (nicht vektorisierte Referenz-Implementierung):

```python
else:
    prior_probabilities = np.zeros((self.max_contexts+1, self.particles))
    for i in range(self.max_contexts+1):
        for j in range(self.particles):
            prior_probabilities[i, j] = coin_state["local_transition_matrix"][
                inds_1[i, j], inds_2[i, j], inds_3[i, j], 
            ]
    coin_state["prior_probabilities"] = prior_probabilities
```

**Bedeutung:**

* Identische Logik, nur als Doppelschleife (leichter zu debuggen, langsamer).

---

####  1.5.2. <a name='BlockCCue-LikelihoodoptionalundPosteriorPredictive'></a>Block C — Cue-Likelihood (optional) und Posterior Predictive

```python
if coin_state["cues_exist"]:
    inds_1 = np.tile(np.arange(self.max_contexts+1)[None], (self.particles, 1)).T
    inds_2 = np.ones((self.max_contexts+1, self.particles), dtype=int) * self.cues[coin_state["trial"]]
    inds_3 = np.tile(np.arange(self.particles)[None], (self.max_contexts+1, 1))
```

**Bedeutung:**

* Jetzt wird für jeden Kontext `i` und Particle `j` die Cue-Wahrscheinlichkeit geholt:
  `local_cue_matrix[i, cue_id, j]`.

Vektorisierte Version:

```python
if self.simple_sampling:
    coin_state["cue_probabilities"] = coin_state["local_cue_matrix"][inds_1, inds_2, inds_3].reshape(
        self.max_contexts+1, self.particles
    )
```

Dann Bayes-Kombination und Normalisierung:

```python
coin_state["predicted_probabilities"] = coin_state["prior_probabilities"] * coin_state["cue_probabilities"]
coin_state["predicted_probabilities"] = coin_state["predicted_probabilities"] / np.sum(
    coin_state["predicted_probabilities"], axis=0, keepdims=True
)
```

**Bedeutung:**

* `predicted_probabilities[:, j]` ist proportional zu `Prior[:, j] × CueLikelihood[:, j]`.
* Normierung pro Particle (Summe über Kontexte = 1).

Ohne Cues:

```python
else:
    coin_state["predicted_probabilities"] = coin_state["prior_probabilities"]
```

---

####  1.5.3. <a name='BlockDOptionalesLogginginself.store'></a>Block D — Optionales Logging in `self.store`

Diese Blöcke beeinflussen die Inferenz nicht, sondern schreiben Diagnostikgrößen in `coin_state`, wenn sie in `self.store` aktiviert sind.

**1) Kalman-Gain im wahrscheinlichsten Kontext (`c*`)**

```python
if "Kalman_gain_given_cstar2" in self.store:
    if coin_state["trial"] > 0:
        max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
        inds = np.arange(self.particles)
        kalman_gain = coin_state["Kalman_gains"][max_inds, inds]
        coin_state["Kalman_gain_given_cstar2"] = np.mean(kalman_gain)
```

* `max_inds[j]`: Index des wahrscheinlichsten Kontextes für Particle `j`
* `Kalman_gains[max_inds, inds]`: nimmt pro Particle den Gain im jeweiligen `c*`
* Mittelwert über Particles wird gespeichert.

**2) State-Mean im `c*`**

```python
if "state_given_cstar2" in self.store:
    if coin_state["trial"] > 0:
        max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
        inds = np.arange(self.particles)
        state = coin_state["state_mean"][max_inds, inds]
        coin_state["state_given_cstar2"] = np.mean(state)
```

**3) Max-Wahrscheinlichkeit (Konfidenzmaß)**

```python
if "predicted_probability_cstar3" in self.store:
    coin_state["predicted_probability_cstar3"] = np.mean(
        np.max(coin_state["predicted_probabilities"], axis=0)
    )
```

* Misst, wie “spitz” die Kontextverteilung pro Particle ist (im Mittel).

---

###  1.6. <a name='predict_statesselfcoin_state'></a>3.2 `predict_states(self, coin_state)`

**Zweck (im Code):** Kalman-Time-Update pro Kontext/Particle: `state_mean`, `state_var`, plus abgeleitete Größen.

####  1.6.1. <a name='BlockAZustandspropagationEquation3imKommentar'></a>Block A — Zustandspropagation (Equation 3 im Kommentar)

```python
coin_state["state_mean"] = coin_state["retention"] * coin_state["state_filtered_mean"] + coin_state["drift"]
coin_state["state_var"] = np.square(coin_state["retention"]) * coin_state["state_filtered_var"] + np.square(self.sigma_process_noise)
```

**Bedeutung:**

* Für jeden Kontext/Particle wird der nächste Zustand vorhergesagt:

  * Mittelwert: `A * x_filtered + b` (hier `retention` = A, `drift` = b)
  * Varianz: `A^2 * P_filtered + Q` (hier `Q = sigma_process_noise^2`)

**Shapes (typisch):**

* `state_filtered_mean`, `state_mean`: `(max_contexts+1, particles)`
* `retention`, `drift`: ebenfalls broadcast-kompatibel (meist gleiche Shape)

---

####  1.6.2. <a name='BlockBInitialisierungneuerKontextenovelstates'></a>Block B — Initialisierung “neuer” Kontexte (novel states)

```python
inds_1 = coin_state["C"]
inds_2 = np.arange(self.particles)

coin_state["state_mean"][inds_1, inds_2] = coin_state["drift"][inds_1, inds_2] / (1 - coin_state["retention"][inds_1, inds_2])
coin_state["state_var"][inds_1, inds_2] = np.square(self.sigma_process_noise) / (1 - np.square(coin_state["retention"][inds_1, inds_2]))
```

**Bedeutung:**

* `coin_state["C"]` liefert pro Particle den Index eines “novel” Kontextes (oder Kontext, der neu aktiviert/erzeugt wurde).
* Für diese Kontexte wird ein stationärer Mittelwert/Varianz des linearen Systems eingesetzt:

  * `E[x] = b / (1-A)`
  * `Var[x] = Q / (1-A^2)`

**Wichtig für das Verständnis:**

* Dieser Block überschreibt die zuvor propagierten Werte **nur** an den Indizes `(C[j], j)`.

---

####  1.6.3. <a name='BlockCMarginalisierteVorhersageberKontexteundParticles'></a>Block C — Marginalisierte Vorhersage über Kontexte und Particles

```python
coin_state["average_state"] = np.sum(coin_state["predicted_probabilities"] * coin_state["state_mean"]) / self.particles
```

**Bedeutung:**

* Gewichteter Kontextmix pro Particle, dann gemittelt über Particles.
* Ergebnis ist ein Skalar (oder 1D), der den “globalen” erwarteten Zustand repräsentiert.

---

####  1.6.4. <a name='BlockDOptionalesLogging:explicitundstate_given_cstar3'></a>Block D — Optionales Logging: `explicit` und `state_given_cstar3`

```python
if "explicit" in self.store:
    if coin_state["trial"] == 0:
        coin_state["explicit"] = np.mean(coin_state["state_mean"][0, :])
    else:
        max_inds = np.argmax(coin_state["responsibilities"], axis=0)
        inds = np.arange(self.particles)
        state_mean = coin_state["state_mean"][max_inds, inds]
        coin_state["explicit"] = np.mean(state_mean)
```

**Bedeutung:**

* Trial 0: nimmt Kontext 0 als Referenz.
* Ab Trial > 0: verwendet `responsibilities` (posterior über Kontexte nach Update-Schritt, nicht die predictive!) und nimmt den MAP-Kontext pro Particle.
* Speichert den Mittelwert der entsprechenden `state_mean`.

```python
if "state_given_cstar3" in self.store:
    max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
    inds = np.arange(self.particles)
    state_mean = coin_state["state_mean"][max_inds, inds]
    coin_state["state_given_cstar3"] = np.mean(state_mean)
```

**Bedeutung:**

* Ähnlich wie oben, aber mit `predicted_probabilities` (prior/cue-basierte predictive Verteilung).

---

###  1.7. <a name='predict_state_feedbackselfcoin_state'></a>3.3 `predict_state_feedback(self, coin_state)`

**Zweck (im Code):** Erwartetes Feedback pro Kontext/Particle sowie motorischer Output; Erzeugung von Beobachtung (Simulation) und Vorhersagefehler.

####  1.7.1. <a name='BlockAFeedback-Meanggf.Bias'></a>Block A — Feedback-Mean (ggf. Bias)

```python
coin_state["state_feedback_mean"] = coin_state["state_mean"]
if "bias" in coin_state:
    coin_state["state_feedback_mean"] += coin_state["bias"]
```

**Bedeutung:**

* Standardfall: Feedback entspricht dem Zustand.
* Optionaler Bias-Term (z. B. visuo-motorischer Offset) wird kontext/particle-spezifisch addiert.

---

####  1.7.2. <a name='BlockBFeedback-VarianzState-VarObservationnoiseBias-Prior'></a>Block B — Feedback-Varianz (State-Var + Observation noise + Bias-Prior)

```python
coin_state["state_feedback_var"] = coin_state["state_var"] + np.square(coin_state["sigma_observation_noise"])
if "bias" in coin_state:
    coin_state["state_feedback_var"] += 1 / self.prior_precision_bias
```

**Bedeutung:**

* Messrauschen wird zur Zustandsunsicherheit addiert.
* Wenn Bias gelernt wird, kommt dessen Prior-Unsicherheit hinzu (`1/prior_precision_bias`).

---

####  1.7.3. <a name='BlockCMarginalisierungvorbereiten'></a>Block C — Marginalisierung vorbereiten

```python
coin_state = self.compute_marginal_distribution(coin_state)
```

**Bedeutung:**

* Abhängigkeiten: typischerweise werden hier aus `state_feedback_mean/var` und `predicted_probabilities` marginale Größen berechnet (konkret hängt das von der Implementierung dieser Funktion ab).

---

####  1.7.4. <a name='BlockDMotorOutputKontextmix'></a>Block D — Motor Output (Kontextmix)

```python
coin_state["motor_output"] = np.sum(coin_state["predicted_probabilities"] * coin_state["state_feedback_mean"]) / self.particles
```

**Bedeutung:**

* Erwarteter Output als gewichteter Kontextmix (und über Particles gemittelt).

Optional:

```python
if "implicit" in self.store:
    coin_state["implicit"] = coin_state["motor_output"] - coin_state["average_state"]
```

**Bedeutung:**

* Definiert eine “implizite” Komponente als Differenz zwischen motorischem Output und dem (bias-freien) `average_state`.

---

####  1.7.5. <a name='BlockEBeobachtungSzeneerzeugenSimulation'></a>Block E — Beobachtung/Szene erzeugen (Simulation)

```python
coin_state["sensory_noise"] = self.sigma_sensory_noise * np.random.randn()
coin_state["motor_noise"] = self.sigma_motor_noise * np.random.randn()

coin_state["state_feedback"] = self.perturbations[coin_state["trial"]] + coin_state["sensory_noise"] + coin_state["motor_noise"]
```

**Bedeutung:**

* Simuliert ein beobachtetes Feedback als:

  * deterministische Störung `perturbations[trial]`
  * plus sensorisches und motorisches Rauschen (skalierte Normalverteilung)

---

####  1.7.6. <a name='BlockFPredictionErrorbroadcastberKontextParticle'></a>Block F — Prediction Error (broadcast über Kontext/Particle)

```python
coin_state["prediction_error"] = coin_state["state_feedback"] - coin_state["state_feedback_mean"]
```

**Bedeutung:**

* `state_feedback` ist i. d. R. ein Skalar pro Trial.
* `state_feedback_mean` ist ein Array `(max_contexts+1, particles)`.
* Ergebnis: `prediction_error` wird als Array gleicher Shape gespeichert (durch Broadcasting):

  * pro Kontext und Particle: “Beobachtung minus erwarteter Feedback-Mittelwert”.



####  1.7.7. <a name='Zusammenfassung'></a>4. Zusammenfassung

Die Implementierung folgt einem konsistenten Zyklus:

* **Kontextposterior** (Übergänge + Cues)
* **Zustandsprior** (Kalman Time Update je Kontext)
* **Feedbackvorhersage** und **Vorhersagefehler**
* **Resampling** und **Sampling** (Particle Filter)
* **Measurement Update** (Kalman-Korrektur)
* **Parameterlernen** über hinreichende Statistiken
* **Logging** zur Analyse


###  1.8. <a name='Erweiterung:simulate_coinSimulations-WrapperundRun-Level-Filter'></a>Erweiterung: `simulate_coin` – Simulations-Wrapper und Run-Level-Filter

Die Funktion `simulate_coin` bildet die **äußere Steuerungsebene** des Modells.
Während `coin_generative_main_loop` die Trial-Dynamik implementiert, verwaltet `simulate_coin`:

* mehrere unabhängige Runs (`self.runs`)
* optionale Einbindung gemessener Adaptation
* Likelihood-Gewichtung und Resampling
* strukturierte Ergebnisrückgabe

---

####  1.8.1. <a name='Initialisierung-1'></a>1. Initialisierung

```python
assert self.perturbations is not None
```

Simulation setzt eine definierte Störungssequenz voraus.

```python
if self.cues is not None:
    self.cues = check_cue_labels(self.cues, self.perturbations)
```

Validierung der Cue-Struktur.

```python
self.set_store_property_for_plots()
num_trials = len(self.perturbations)
temp = []
```

* Aktiviert ggf. Logging-Variablen
* Bestimmt Anzahl Trials
* `temp` sammelt Ergebnisse pro Run

---

####  1.8.2. <a name='FallA:KeineAdaptationsdaten'></a>2. Fall A: Keine Adaptationsdaten

```python
if self.adaptation is None or len(self.adaptation) == 0:
```

→ reine Vorwärtssimulation

```python
trials = np.arange(num_trials)
```

Alle Trials werden simuliert.

Parallel oder seriell:

```python
coin_state = self.coin_generative_main_loop(trials)
temp.append(coin_state["stored"])
```

Gewichte:

```python
w = np.ones(self.runs) / self.runs
```

Alle Runs sind gleich gewichtet.

---

####  1.8.3. <a name='FallB:AdaptationvorhandenRun-LevelParticleFilter'></a>3. Fall B: Adaptation vorhanden (Run-Level Particle Filter)

Wenn `self.adaptation` definiert ist, wird ein **Sequential Monte Carlo** Verfahren auf Run-Ebene angewendet.

---

##### 3.1 Vorbereitung

```python
adaptation_trials = np.where(~np.isnan(self.adaptation))[0]
w = np.ones(self.runs) / self.runs
ESS_threshold = 0.5 * self.runs
```

* Nur Trials mit Messwert werden zur Gewichtung genutzt
* ESS bestimmt Resampling-Schwelle

---

##### 3.2 Segmentweise Simulation

Zwischen zwei Mess-Trials wird blockweise simuliert:

```python
coin_state_out[n] = self.coin_generative_main_loop(trials, coin_state_in[n])
```

* Startzustand kommt aus vorherigem Segment
* Jeder Run wird separat fortgeführt


---

##### 3.3 Likelihood-Berechnung

Am jeweiligen Adaptationstrial:

```python
model_error = motor_output - adaptation
```

Annahme: Gaussian mit Varianz `sigma_motor_noise²`

```python
log_likelihood =
    - log(2πσ²)
    - error² / (2σ²)
```

---

##### 3.4 Gewichtsupdating

```python
l_w = log_likelihood + log(w)
w = exp(l_w - log_sum_exp(l_w))
```

Bayes-Update:
Posterior ∝ Likelihood × Prior


---

##### 3.5 Effective Sample Size (ESS)

```python
ESS = 1 / sum(w²)
```

Wenn:

```python
ESS < 0.5 * runs
```

→ Resampling mittels `systematic_resampling(w)`
→ Gewichte werden zurück auf uniform gesetzt.

---

####  1.8.4. <a name='SimulationnachletztemMesspunkt'></a>4. Simulation nach letztem Messpunkt

Falls noch Trials verbleiben, werden diese ohne weitere Gewichtsanpassung simuliert.

---

####  1.8.5. <a name='Rckgabeformat'></a>5. Rückgabeformat

```python
S["runs"][n] = temp[n]
S["weights"] = w
S["properties"] = self
```

Optional werden Plots erzeugt, wenn entsprechende Flags gesetzt sind.

---

####  1.8.6. <a name='Gesamteinordnung'></a>6. Gesamteinordnung

`simulate_coin` implementiert eine **zweistufige Inferenzstruktur**:

1. **Innerer Filter:** Kontext- und Zustandsinferenz pro Trial (`coin_generative_main_loop`)
2. **Äußerer Filter:** Gewichtung ganzer Runs anhand beobachteter Adaptation

Damit entsteht ein hierarchisches Sequential-Monte-Carlo-Verfahren:
Kontextinferenz innerhalb eines Runs, Modellhypothesen-Selektion über Runs hinweg.


Perfekt — hier sind zwei ausformulierte Unterkapitel im gleichen sachlichen Stil wie dein bisheriges Dokument, inklusive LaTeX-Formeln und klarer Zuordnung zur Codebasis.

---

##  2. <a name='Theorie:UrsprnglichesCue-ModellimCOIN'></a>Theorie: Ursprüngliches Cue-Modell im COIN

###  2.1. <a name='KontextalslatenteMarkov-Variable'></a>1. Kontext als latente Markov-Variable

Im COIN-Modell ist der Kontext ( c_t ) eine latente diskrete Variable.
Das Modell lässt sich als nichtparametrisches Hidden Markov Model (HMM) formulieren:

$p(c_t \mid c_{1:t-1}) = p(c_t \mid c_{t-1})$


Die vollständige Faktorisierung pro Trial lautet:

$p(c_t, x_t, y_t, q_t) =$
$p(c_t \mid c_{t-1})
; p(x_t \mid x_{t-1}, c_t)
; p(y_t \mid x_t)
; p(q_t \mid c_t)$


Dabei gilt:

* ( $c_t$ ): Kontext
* ( $x_t$ ): latenter Zustand
* ( $y_t$ ): beobachtetes Feedback
* ( $q_t$ ): diskreter Cue



###  2.2. <a name='bergngezwischenKontextenMarkovChain'></a>2. Übergänge zwischen Kontexten (Markov Chain)

Die Kontextdynamik folgt einer Markov-Kette:

$c_t \sim \pi_{c_{t-1}}$

mit


$\pi_i \sim \text{DP}(\alpha, \beta)$

Hierbei:

* ( $\beta \sim \text{GEM}(\gamma)$ ) ist die globale Basisverteilung
* ( $\pi_i$ ) ist die kontextspezifische Übergangsverteilung

Die resultierende Transition-Matrix lautet:

$\Pi_{ij} = p(c_t=j \mid c_{t-1}=i)$

Im sticky-HDP-HMM wird zusätzlich ein Selbstübergangs-Bias (\kappa) ergänzt:

$\Pi_{ij}
\propto
\alpha \beta_j
+
n_{ij}
+
\kappa \mathbf{1}(i=j)
$

**Code-Zuordnung**

* Zählungen ($n_{ij}$):
  `update_sufficient_statistics_global_transition_probabilities()`
* Sampling von ($\beta$):
  `sample_global_transition_probabilities()`
* Konstruktion der lokalen Transition-Matrix:
  `update_local_transition_matrix()`



###  2.3. <a name='Cue-ModellimursprnglichenCOIN'></a>3. Cue-Modell im ursprünglichen COIN

Im Originalmodell existiert ein einzelner diskreter Cue ( q_t ).

Der Cue wirkt als Emissionswahrscheinlichkeit:


$p(q_t \mid c_t)$


Analog zu den Kontexttransitionen wird eine diskrete Emissionsverteilung pro Kontext gelernt:

$\phi_c(k) = p(q_t = k \mid c_t=c)$

Diese Verteilungen werden ebenfalls über einen Dirichlet-Prozess modelliert:

$\phi_c \sim \text{DP}(\alpha_{\text{cue}}, \beta_{\text{cue}})$



###  2.4. <a name='KontextvorhersagemitCue'></a>4. Kontextvorhersage mit Cue

Vor Beobachtung des Feedbacks ergibt sich die prädiktive Kontextverteilung:


$p(c_t \mid q_t)
\propto
p(c_t \mid c_{t-1})
; p(q_t \mid c_t)$

Im Code:

* ( $p(c_t \mid c_{t-1})$ ) → `prior_probabilities`
* ( $p(q_t \mid c_t)$ ) → `cue_probabilities`
* Produkt + Normierung → `predicted_probabilities`

Damit beeinflusst der Cue direkt die Inferenz über den aktuellen Kontext.



##  3. <a name='Theorie:ErweiterungaufzweiCue-Kanle'></a>Theorie: Erweiterung auf zwei Cue-Kanäle

###  3.1. <a name='Motivation'></a>1. Motivation

Ziel der Erweiterung ist es, Kontexte nicht nur durch einen einzelnen Hinweisreiz zu definieren, sondern durch eine Kombination zweier Merkmalsdimensionen:


$q_t = (q^A_t, q^B_t)$


Dies erlaubt es, zu testen, ob vorhandenes Wissen über einzelne Cue-Dimensionen in neu kombinierten Situationen korrekt integriert wird.


###  3.2. <a name='Modellannahme:BedingteUnabhngigkeit'></a>2. Modellannahme: Bedingte Unabhängigkeit

Die gewählte Modellierung basiert auf der Annahme:


$p(q^A_t, q^B_t \mid c_t)=p(q^A_t \mid c_t)
\cdot
p(q^B_t \mid c_t)$

Das entspricht einer faktorisierenden Emissionsstruktur.

Damit ergibt sich die neue Kontextvorhersage:

$p(c_t \mid q^A_t, q^B_t)
\propto
p(c_t \mid c_{t-1})
\cdot
p(q^A_t \mid c_t)
\cdot
p(q^B_t \mid c_t)$



###  3.3. <a name='Alternativenichtgewhlt:Joint-Cue'></a>3. Alternative (nicht gewählt): Joint-Cue

Man könnte alternativ


$\tilde{q}_t = (q^A_t, q^B_t)$


als ein gemeinsames diskretes Symbol behandeln:


$p(\tilde{q}_t \mid c_t)$


Dies würde jedoch:

* die Alphabetgröße auf (|A|\cdot|B|) erhöhen
* keine explizite Generalisierung über Dimensionen erlauben

Das Produktmodell erlaubt dagegen Rekombination und Generalisierung.



###  3.4. <a name='TheoretischeStellenderModifikation'></a>4. Theoretische Stellen der Modifikation

Die Erweiterung betrifft ausschließlich den Emissionsteil des HMM.

####  3.4.1. <a name='1Cue-Emissionen'></a>(1) Cue-Emissionen

Statt:


$\phi_c(k)$


gibt es nun:

$\phi^A_c(k), \qquad \phi^B_c(k)$

→ Zwei unabhängige Dirichlet-Prozesse.

Betroffene Code-Bereiche:

* `initialise_coin()`
  → Einführung von `n_cue_a`, `n_cue_b`, `Q_a`, `Q_b`
* `update_sufficient_statistics_global_cue_probabilities()`
  → getrennte Zählung für (A) und (B)
* `sample_global_cue_probabilities()`
  → getrenntes DP-Sampling
* `update_local_cue_matrix()`
  → zwei lokale Emissionsmatrizen



####  3.4.2. <a name='2Kontextvorhersage'></a>(2) Kontextvorhersage

In `predict_context()` wird nun implementiert:

`cue_probabilities=cue_probabilities_a * cue_probabilities_b`


Theoretisch entspricht dies exakt dem Produktterm

$p(q^A_t \mid c_t) p(q^B_t \mid c_t)$



####  3.4.3. <a name='3Resampling-Konsistenz'></a>(3) Resampling-Konsistenz

Da das Modell als Particle-Filter implementiert ist, müssen alle cue-abhängigen Parameter beim Resampling konsistent mitgeführt werden:

* `global_cue_probabilities_a/b`
* `n_cue_a/b`
* `local_cue_matrix_a/b`

Dies ist eine algorithmische Notwendigkeit, keine theoretische Modifikation.



###  3.5. <a name='InterpretationderErweiterung'></a>5. Interpretation der Erweiterung

Die 2-Cue-Version entspricht einem HMM mit faktorisierter Emissionsstruktur:

$p(y_t, q^A_t, q^B_t \mid c_t)=
p(y_t \mid x_t)
\cdot
p(q^A_t \mid c_t)
\cdot
p(q^B_t \mid c_t)$


Damit bleibt:

* die Kontextdynamik unverändert (Markov + HDP)
* die Zustandsdynamik unverändert (lineares Gauss-Modell)
* ausschließlich der Emissionsblock wird erweitert

Die strukturelle Komplexität des Modells steigt nur in der Cue-Emission, nicht in der Kontext- oder Zustandsdynamik.


##  4. <a name='FormalegenerativeSpezifikationdeserweitertenCOIN-Modells'></a>Formale generative Spezifikation des erweiterten COIN-Modells

###  4.1. <a name='berblick'></a>1. Überblick

Das erweiterte COIN-Modell ist ein nichtparametrisches Hidden-Markov-Modell mit:

* unendlich vielen potentiellen Kontexten (HDP-HMM)
* linearen, gaußschen Zustandsdynamiken pro Kontext
* zwei faktorisierenden diskreten Cue-Emissionen
* kontinuierlichem Feedback



###  4.2. <a name='GlobalePriors'></a>2. Globale Priors

####  4.2.1. <a name='GlobalerKontextprozess'></a>2.1 Globaler Kontextprozess

Die globale Kontextbasisverteilung folgt einem Stick-Breaking-Prozess:


$\beta \sim \text{GEM}(\gamma)$


mit

$\beta_k = v_k \prod_{l<k} (1 - v_l),
\qquad
v_k \sim \text{Beta}(1,\gamma)$




####  4.2.2. <a name='Kontextspezifischebergangsverteilungen'></a>2.2 Kontextspezifische Übergangsverteilungen

Für jeden Kontext ( $i$ ):


$\pi_i \sim \text{DP}(\alpha + \kappa, \tilde{\beta}_i)$

mit sticky-Anpassung


$\tilde{\beta}_{ij}
=\frac{\alpha \beta_j + \kappa \mathbf{1}(i=j)}{\alpha + \kappa}$

Damit gilt:


$c_t \mid c_{t-1}
\sim
\pi_{c_{t-1}}$



####  4.2.3. <a name='Cue-BasisverteilungenzweiKanle'></a>2.3 Cue-Basisverteilungen (zwei Kanäle)

Für beide Cue-Kanäle existieren separate Dirichlet-Prozesse:


$\beta^{A} \sim \text{GEM}(\gamma_{\text{cue}})$

$\beta^{B} \sim \text{GEM}(\gamma_{\text{cue}})$


Für jeden Kontext:


$\phi^{A}*c \sim \text{DP}(\alpha*{\text{cue}}, \beta^{A})$


$\phi^{B}*c \sim \text{DP}(\alpha*{\text{cue}}, \beta^{B})$



####  4.2.4. <a name='ZustandsdynamikproKontext'></a>2.4 Zustandsdynamik pro Kontext

Für jeden Kontext ( $c$ ):


$a_c \sim \mathcal{N}(\mu_a, \sigma_a^2)$


$d_c \sim \mathcal{N}(0, \sigma_d^2)$

Hierbei:

* ( $a_c$ ): retention
* ( $d_c$ ): drift


###  4.3. <a name='GenerativerProzessproTrial'></a>3. Generativer Prozess pro Trial

Für $( t = 1, \dots, T )$:


####  4.3.1. <a name='Kontext'></a>3.1 Kontext


$c_t \mid c_{t-1}
\sim
\pi_{c_{t-1}}$




####  4.3.2. <a name='Zustand'></a>3.2 Zustand


$x_t=a_{c_t} x_{t-1}+d_{c_t}+\varepsilon_t$


$\varepsilon_t \sim \mathcal{N}(0, \sigma_{\text{process}}^2)$



####  4.3.3. <a name='CuesfaktorisierteEmission'></a>3.3 Cues (faktorisierte Emission)


$q^A_t \mid c_t \sim \phi^{A}_{c_t}$



$q^B_t \mid c_t \sim \phi^{B}_{c_t}$


Bedingte Unabhängigkeit:


$p(q^A_t, q^B_t \mid c_t)
=p(q^A_t \mid c_t);p(q^B_t \mid c_t)$



####  4.3.4. <a name='Feedback'></a>3.4 Feedback

Optionaler Bias:


$b_c \sim \mathcal{N}(0, \sigma_b^2)$

Messmodell:


$y_t
=x_t+b_{c_t}+\eta_t$


$\eta_t \sim \mathcal{N}(0, \sigma_{\text{obs}}^2)$



###  4.4. <a name='VollstndigeFaktorisierung'></a>4. Vollständige Faktorisierung

Die vollständige gemeinsame Verteilung lautet:


$p(\beta, {\pi_i}, {\phi^A_i}, {\phi^B_i},
{a_i,d_i},
c_{1:T}, x_{1:T}, q^A_{1:T}, q^B_{1:T}, y_{1:T})$
$=p(\beta)
\prod_i p(\pi_i \mid \beta)
\prod_i p(\phi^A_i \mid \beta^A)
\prod_i p(\phi^B_i \mid \beta^B)
\prod_i p(a_i) p(d_i)$
$\quad \times
p(c_1)
\prod_{t=2}^T p(c_t \mid c_{t-1})$
$\quad \times
p(x_1)
\prod_{t=2}^T p(x_t \mid x_{t-1}, c_t)$
$\quad \times
\prod_{t=1}^T
p(q^A_t \mid c_t)
p(q^B_t \mid c_t)
p(y_t \mid x_t, c_t)$



###  4.5. <a name='Inferenzstruktur'></a>5. Inferenzstruktur

Das Modell entspricht:

* einem sticky HDP-HMM
* mit linearem Gauß-Zustandsmodell
* und faktorisierter diskreter Emission

Die Inferenz erfolgt mittels:

* Particle-Filter über Kontexte
* Kalman-Filter über Zustände
* Gibbs-Sampling über DP-Parameter


###  4.6. <a name='TheoretischeEinordnungder2-Cue-Erweiterung'></a>6. Theoretische Einordnung der 2-Cue-Erweiterung

Wichtig:

Die Erweiterung verändert **ausschließlich** den Emissionsblock:

Original:

$p(q_t \mid c_t)$

Erweitert:

$p(q^A_t \mid c_t)
\cdot
p(q^B_t \mid c_t)$

Die Kontextdynamik, Zustandsdynamik und DP-Struktur bleiben unverändert.


###  4.7. <a name='InterpretationfrdieStudie'></a>7. Interpretation für die Studie

Das Modell erlaubt nun:

* Lernen separater statistischer Strukturen pro Cue-Dimension
* Rekombination bekannter Cue-Elemente
* Test von Transfer auf neue Cue-Kombinationen

Eine neu zusammengesetzte Situation entspricht:


$(q^A_{\text{bekannt}}, q^B_{\text{bekannt}})$

Das Modell generalisiert korrekt genau dann, wenn:


$p(c \mid q^A, q^B)$

aus der Produktstruktur sinnvoll rekonstruiert werden kann.




| Aspekt            | Original (1 Cue)                                         | Erweiterung (2 Cues)                                                               |
| ----------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Cue pro Trial     | ($q_t$)                                                    | (($q^A_t, q^B_t$))                                                                   |
| Emission          | (p($q_t\mid$ $c_t$))                                         | $(p(q^A_t\mid c_t)$,$p(q^B_t\mid c_t)$)                                                |
| Annahme           | 1 diskreter Kanal                                        | bedingte Unabhängigkeit der Kanäle                                                 |
| Cue-Counts        | $(n_{\text{cue}}$$(c,q)$)                                    | $(n_{\text{cue}}^A(c,q^A))$,$(n_{\text{cue}}^B(c,q^B))$                               |
| Globale Cue-Basis | $(\beta_{\text{cue}})$                                     | $(\beta^A_{\text{cue}}, \beta^B_{\text{cue}})$                                       |
| Lokale Cue-Matrix | $(\Phi(c,q))$                                              | $(\Phi^A(c,q^A), \Phi^B(c,q^B))$                                                     |
| Kontextvorhersage | $(p(c_t\mid q_t)\propto p(c_t\mid c_{t-1})p(q_t\mid c_t))$ | $(p(c_t\mid q^A_t,q^B_t)\propto p(c_t\mid c_{t-1})p(q^A_t\mid c_t)p(q^B_t\mid c_t))$ |
| Wo im Code        | `local_cue_matrix`, `n_cue`, `Q`                         | `*_a/*_b`, `n_cue_a/b`, `Q_a/b`                                                    |

##  5. <a name='Zusammenfassend'></a>Zusammenfassend

###  5.1. <a name='EinfachePipeline'></a>1) Einfache “Pipeline” 

**COIN = Kontext (diskret) + Zustand (kontinuierlich) + Cues (diskret) + Feedback (kontinuierlich)**
Inferenz läuft **pro Trial** als: **Kontext schätzen → Zustand vorhersagen → Feedback vorhersagen → Beobachtung → Korrigieren → Lernen**.


###  5.2. <a name='Modell-PipelinegenerativerBlick:wiedieDatenentstehen'></a>2) Modell-Pipeline (generativer Blick: “wie die Daten entstehen”)

Pro Trial (t):

1. **Kontext-Dynamik (HMM / Markov Chain)**
   
   $c_t \sim p(c_t \mid c_{t-1}) = \Pi_{c_{t-1},:}$

* ($\Pi$) ist die Transition-Matrix (kontextabhängige Übergänge).

2. **Zustands-Dynamik (lineares Gaußmodell / Kalman)**
   
   $x_t = a_{c_t} x_{t-1} + d_{c_t} + \varepsilon_t,\quad \varepsilon_t \sim \mathcal N(0,\sigma^2_{\text{process}})$
   

3. **Cue-Emission (Original: 1 Cue, deine Erweiterung: 2 Cues)**

* Original:
  
  $q_t \sim p(q_t \mid c_t)$
  
* Erweiterung:
  
  $q_t=(q_t^A,q_t^B),\qquad p(q_t^A,q_t^B\mid c_t)=p(q_t^A\mid c_t),p(q_t^B\mid c_t)$
  

4. **Feedback/Beobachtung (mit optionalem Bias)**
   
   $y_t = x_t + b_{c_t} + \eta_t,\quad \eta_t \sim \mathcal N(0,\sigma^2_{\text{obs}})$
   

**Ein-Satz-Zusammenfassung:**
„Ein sticky HDP-HMM wählt den Kontext (c_t), ein Kalman-Modell entwickelt den Zustand (x_t), und Cues geben zusätzliche Evidenz für den Kontext; daraus entsteht das beobachtete Feedback (y_t).“



###  5.3. <a name='Algorithmus-PipelineCodeInferenz:wasproTrialpassiert'></a>3) Algorithmus-Pipeline (Code / Inferenz: “was pro Trial passiert”)

####  5.3.1. <a name='Trial-Schleifeincoin_generative_main_loop'></a>Trial-Schleife in `coin_generative_main_loop`

**Inputs:** vorheriger Kontext pro Particle, Transition/Cue-Parameter, gefilterter Zustand, aktuelle Cue(s), Störung/Feedback.

**A) Prediction (vor Beobachtung):**

1. **Kontext-Prior aus Transition**

   * `predict_context`:
     
     $p(c_t\mid c_{t-1}) \Rightarrow prior \ probabilities$
     

2. **Cue-Likelihood multiplizieren (falls Cues aktiv)**

   * Original:
     
     $p(c_t\mid q_t) \propto p(c_t\mid c_{t-1}),p(q_t\mid c_t)$
     
   * Erweiterung (du):
     
     $p(c_t\mid q_t^A,q_t^B) \propto p(c_t\mid c_{t-1}),p(q_t^A\mid c_t),p(q_t^B\mid c_t)$
     
   * im Code: `predicted_probabilities`

3. **Zustand vorhersagen (Kalman Time Update)**

   * `predict_states`:
     
     $\mu^- = a\mu + d,\qquad P^- = a^2 P + Q$
     

4. **Feedback/Motor-Output vorhersagen**

   * `predict_state_feedback`: erwartetes Feedback, `motor_output`, `prediction_error`

**B) Inference / Filtering (nach Beobachtung):**
5. **Resampling (Particle Filter)**

* `resample_particles`: schlechte Particles weg, gute duplizieren

6. **Kontext ziehen**

   * `sample_context`: konkretes (c_t) pro Particle

7. **Korrektur des Zustands (Kalman Measurement Update)**

   * `update_belief_about_states` + `sample_states`:
     [
     \mu^+ , P^+ \text{ aus Beobachtung } y_t
     ]

**C) Learning:**
8. **Hinreichende Statistiken updaten**

* `update_sufficient_statistics_for_parameters`

9. **Parameter samplen / updaten**

   * `sample_parameters` (z.B. retention/drift, Transition/Cue-Parameter)

**D) Logging:**
10. `store_variables`

---

###  5.4. <a name='WarumDirichletProcessChineseRestaurantFranchiseKurz-ErklrungpassendzurPipeline'></a>4) “Warum Dirichlet Process / Chinese Restaurant (Franchise)?” – Kurz-Erklärung passend zur Pipeline

Das COIN nutzt eine **nichtparametrische** Kontextstruktur: die Anzahl Kontexte ist nicht fix.

* **HDP-HMM Idee:**
  Es gibt eine globale Basisverteilung ($\beta$) über unendlich viele mögliche Kontexte.
  Für jeden Kontext ($i$) gibt es eine eigene Übergangsverteilung ($\pi_i$) (die Zeile der Transition-Matrix).
  
  $\beta \sim \text{GEM}(\gamma),\qquad \pi_i \sim \text{DP}(\alpha,\beta)$
  
* **Sticky-Erweiterung:** mehr Selbstübergänge (Kontext bleibt eher gleich), über (\kappa).

**Chinese Restaurant Franchise (CRF):**
„Jeder Kontext ist ein Restaurant. Kunden sind Übergänge: wenn ich im Kontext (i) bin, ‘sitze’ ich im Restaurant (i) und wähle den nächsten Kontext als Gericht. Häufig gewählte Gerichte werden wahrscheinlicher (Counts), und neue Gerichte können entstehen (neue Kontexte).“

**Cues im selben Stil:**
Wie ein zweites Emissionsmodell: pro Kontext gibt es Wahrscheinlichkeiten für Cue-Symbole, ebenfalls DP/Counts-basiert.



###  5.5. <a name='DeineErweiterung:wasndertsichwirklichinderPipeline'></a>5) Deine Erweiterung: was ändert sich *wirklich* in der Pipeline?

####  5.5.1. <a name='Unverndert'></a>Unverändert

* Kontext-Markov-Dynamik (HDP-HMM / Transition)
* Kalman-Teil (Zustandsdynamik, Measurement Update)
* Resampling/Sampling-Logik (Particle Filter)
* Run-Level Filter (`simulate_coin`) bleibt strukturell gleich

####  5.5.2. <a name='GendertnurEmissionsblockderCuesKontextvorhersage'></a>Geändert (nur Emissionsblock der Cues + Kontextvorhersage)

**Vorher (1 Cue):**

$p(c_t\mid q_t)\propto p(c_t\mid c_{t-1}),p(q_t\mid c_t)$


**Nachher (2 Cues, faktorisierte Emission):**

$p(c_t\mid q_t^A,q_t^B)\propto p(c_t\mid c_{t-1}),p(q_t^A\mid c_t),p(q_t^B\mid c_t)$


**Code-Mapping (kurz, “wo muss ich hinschauen?”):**

* `initialise_coin()` → neue Strukturen: `n_cue_a/b`, `Q_a/b`, `local_cue_matrix_a/b`
* `update_sufficient_statistics_global_cue_probabilities()` → getrennte Counts
* `sample_global_cue_probabilities()` → getrenntes Sampling
* `update_local_cue_matrix()` → zwei Matrizen
* `predict_context()` →
  `cue_probabilities = cue_probabilities_a * cue_probabilities_b`

**Intuition in 1 Satz:**
„Zwei unabhängige Hinweisquellen liefern Evidenz für denselben Kontext; im Bayes-Update multipliziere ich die Likelihoods.“

---

###  5.6. <a name='minimaltext'></a>6) minimal text

COIN ist ein Hidden-Markov-Modell über Kontexte plus ein Kalman-Modell über Zustände. Pro Trial schätze ich zuerst die Kontextwahrscheinlichkeit aus Transitionen und Cues, prognostiziere dann den Zustand und das Feedback, vergleiche mit der Beobachtung, mache ein Kalman-Update für den Zustand und resample Particles für die Kontext-Hypothesen. Danach update ich Counts/Parameter (HDP/Dirichlet-Process). Meine Erweiterung ändert nur den Cue-Emissionsteil: statt einem Cue nutze ich zwei unabhängige Cue-Kanäle, deren Likelihoods im Kontextupdate multipliziert werden.



##  6. <a name='PlotsMglichkeiten'></a>Plots Möglichkeiten

Im COIN-Modell (Contextual Inference; Wolpert et al.) gibt es drei zentrale Ebenen:

1. **Kontext-Inferenz** (welcher Kontext ist aktiv?)
2. **Zustandsschätzung pro Kontext** (interne Adaptationszustände)
3. **Parameter pro Kontext** (Retention, Drift, Bias etc.)


###  6.1. <a name='Kontextwahrscheinlichkeiten'></a>1. Kontextwahrscheinlichkeiten

####  6.1.1. <a name='plot_predicted_probabilities'></a>`plot_predicted_probabilities`

Zeigt die **a-priori Kontextwahrscheinlichkeiten**

$P(c_t \mid \text{Vergangenheit})$
→ Vorhersage, welcher Kontext im nächsten Trial aktiv sein wird (vor Beobachtung des Fehlers).

---

####  6.1.2. <a name='plot_responsibilities'></a>`plot_responsibilities`

Zeigt die **posterioren Kontextwahrscheinlichkeiten**

$P(c_t \mid \text{Daten bis } t)$
→ Nach Fehlerbeobachtung aktualisierte Wahrscheinlichkeiten.
Das ist die eigentliche **Kontextinferenz**.

---

####  6.1.3. <a name='plot_stationary_probabilities'></a>`plot_stationary_probabilities`

Zeigt die **stationäre Verteilung der Kontext-Transition-Matrix**.
→ Langfristige Basiswahrscheinlichkeit jedes Kontexts, wenn keine Evidenz vorliegt.

---

####  6.1.4. <a name='plot_global_transition_probabilities'></a>`plot_global_transition_probabilities`

Globale Übergangsmatrix zwischen Kontexten

$P(c_t \mid c_{t-1})$

---

####  6.1.5. <a name='plot_local_transition_probabilities'></a>`plot_local_transition_probabilities`

Trial-spezifische (gelernte) Übergangswahrscheinlichkeiten.
→ Wie stark das Modell aktuell Kontextwechsel erwartet.

---

####  6.1.6. <a name='plot_global_cue_probabilities'></a>`plot_global_cue_probabilities`

Globale Wahrscheinlichkeiten von Cues gegeben Kontext.

$P(\text{Cue} \mid c)$

---

####  6.1.7. <a name='plot_local_cue_probabilities'></a>`plot_local_cue_probabilities`

Gelernte / aktualisierte Cue-Wahrscheinlichkeiten.

---

###  6.2. <a name='ZustandsschtzungStateDynamics'></a>2. Zustandsschätzung (State Dynamics)

Im COIN hat **jeder Kontext seinen eigenen linearen dynamischen Zustand**:

$x_{t} = a_c x_{t-1} + d_c + \text{noise}$

---

####  6.2.1. <a name='plot_state_given_context'></a>`plot_state_given_context`

Zeigt die Zustandsverteilung

$P(x_t \mid c)$
für jeden Kontext getrennt.

---

####  6.2.2. <a name='plot_state'></a>`plot_state`

Gesamterwarteter Zustand (über Kontexte gemittelt):

$\sum_c P(c_t) , x_t^{(c)}$

→ Das ist die **motorische Ausgabe-Vorhersage**.

---

####  6.2.3. <a name='plot_average_state'></a>`plot_average_state`

Zeitlicher Mittelwert von `plot_state`.

---

####  6.2.4. <a name='plot_state_feedback'></a>`plot_state_feedback`

Vorhergesagte sensorische Konsequenz (state → feedback mapping).

---

###  6.3. <a name='KontextparameterRetentionDriftBias'></a>3. Kontextparameter (Retention, Drift, Bias)

Jeder Kontext hat eigene Parameter:

* **Retention (a)** → Gedächtnisfaktor
* **Drift (d)** → konstanter Offset
* **Bias** → systematische Verschiebung

---

####  6.3.1. <a name='plot_retention_given_context'></a>`plot_retention_given_context`

Posterior-Verteilung von ( $a_c$ ) pro Kontext.

---

####  6.3.2. <a name='plot_drift_given_context'></a>`plot_drift_given_context`

Posterior-Verteilung von ( $d_c$ ) pro Kontext.

---

####  6.3.3. <a name='plot_bias_given_context'></a>`plot_bias_given_context`

Posterior-Verteilung des Bias pro Kontext.

---

####  6.3.4. <a name='plot_bias'></a>`plot_bias`

Über Kontexte gemittelter Bias.

---

####  6.3.5. <a name='plot_average_bias'></a>`plot_average_bias`

Zeitlicher Mittelwert des globalen Bias.

---

###  6.4. <a name='Explizitevs.ImpliziteKomponente'></a>4. Explizite vs. Implizite Komponente

COIN kann die Adaptation zerlegen in:


$\text{Gesamtanpassung} = \text{explizit} + \text{implizit}$

---

####  6.4.1. <a name='plot_explicit_component'></a>`plot_explicit_component`

Zeigt den Anteil der Anpassung, der durch **bewusste Kontextinferenz** entsteht
→ hauptsächlich durch Kontextwahrscheinlichkeiten moduliert.

---

####  6.4.2. <a name='plot_implicit_component'></a>`plot_implicit_component`

Zeigt die **zustandsbasierte Kalman-Anpassung innerhalb eines Kontexts**, unabhängig vom bewussten Kontextwechsel.

Das ist die „klassische“ implizite motorische Adaptation:
Fehler → Kalman Gain → Zustandsupdate.


---

###  6.5. <a name='KalmanGain'></a>5. Kalman Gain

####  6.5.1. <a name='plot_Kalman_gain_given_contextimplizitbercstarVarianten'></a>`plot_Kalman_gain_given_context` (implizit über cstar Varianten)

Zeigt den Kalman-Gain:


$K_t = \frac{\text{Unsicherheit Zustand}}{\text{Unsicherheit Zustand} + \text{Unsicherheit Rauschen}}$

→ Wie stark Fehler das State-Update beeinflusst.

---

###  6.6. <a name='cVariantenwichtig'></a>6. c* Varianten (wichtig)

COIN unterscheidet drei „dominante“ Kontexte:

| Symbol | Bedeutung                                                            |
| ------ | -------------------------------------------------------------------- |
| cstar1 | Kontext mit höchster **Responsibility** (posterior, aktueller Trial) |
| cstar2 | Kontext mit höchster **predicted probability für nächsten Trial**    |
| cstar3 | Kontext mit höchster **predicted probability für aktuellen Trial**   |

---

####  6.6.1. <a name='plot_state_given_cstar1'></a>`plot_state_given_cstar1`

State-Verlauf nur für den Kontext, der gerade am wahrscheinlichsten war (posterior).

---

####  6.6.2. <a name='plot_Kalman_gain_given_cstar1'></a>`plot_Kalman_gain_given_cstar1`

Kalman Gain dieses aktuell dominanten Kontexts.

---

####  6.6.3. <a name='plot_predicted_probability_cstar1'></a>`plot_predicted_probability_cstar1`

Posterior-Wahrscheinlichkeit dieses Kontexts.

---

Analog:

####  6.6.4. <a name='plot_state_given_cstar2'></a>`plot_state_given_cstar2`

State für Kontext mit höchster zukünftiger Wahrscheinlichkeit.

####  6.6.5. <a name='plot_Kalman_gain_given_cstar2'></a>`plot_Kalman_gain_given_cstar2`

Kalman Gain dieses Kontexts.

####  6.6.6. <a name='plot_predicted_probability_cstar3'></a>`plot_predicted_probability_cstar3`

A-priori Wahrscheinlichkeit des wahrscheinlichsten aktuellen Kontexts.

####  6.6.7. <a name='plot_state_given_cstar3'></a>`plot_state_given_cstar3`

State dieses Kontexts.

---

###  6.7. <a name='ZusammenfassungnachModell-Ebene'></a>Zusammenfassung nach Modell-Ebene

**Kontextinferenz**

* predicted_probabilities
* responsibilities
* stationary_probabilities
* transition probabilities
* cue probabilities

**Zustandsdynamik**

* state_given_context
* state
* average_state
* state_feedback
* Kalman_gain_*

**Kontextparameter**

* retention_given_context
* drift_given_context
* bias_given_context
* bias
* average_bias

**Lernzerlegung**

* explicit_component
* implicit_component



