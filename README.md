

#  1. <a name='berblick'></a>Überblick

Dieses Repository dient zur Definition, Simulation und Auswertung experimenteller Abläufe mit dem COIN-Modell.

Der typische Ablauf ist:

1. Experiment über Segmente definieren
2. COIN-Modell konfigurieren
3. Simulation ausführen
4. Plots im Ordner `figures/` speichern

Inhaltsverzeichnis: 
<!-- TOC -->

- [1. Überblick](#1-überblick)
  - [2. Repository-Struktur](#2-repository-struktur)
  - [3. Rolle von `experimental_designe.py`](#3-rolle-von-experimental_designepy)
  - [4. Experimentdefinition](#4-experimentdefinition)
    - [4.1. Bedeutung der Einträge](#41-bedeutung-der-einträge)
  - [5. Modellkonfiguration](#5-modellkonfiguration)
  - [6. Plots](#6-plots)
  - [7. Ausführen](#7-ausführen)
  - [8. Benötigte Python-Pakete](#8-benötigte-python-pakete)

<!-- /TOC -->
---

##  2. <a name='Repository-Struktur'></a>Repository-Struktur

- **`experimental_designe.py`**  
  Zentrale Datei für die Durchführung eines Experiments. Hier werden das experimentelle Design festgelegt, das COIN-Modell initialisiert, die Simulation gestartet und zusätzliche Auswertungen ergänzt.

- **`coin.py`**  
  Implementierung des COIN-Modells. Enthält die Modelllogik sowie die internen Standardplots und weiterführende Auswertungsfunktionen.

- **`utils/`**  
  Hilfsfunktionen für Modell und Simulation.

- **`figures/`**  
  Ausgabeordner für erzeugte Abbildungen.

- **`test_files/`**  
  Ältere Skripte, Debugging-Dateien und experimentelle Erweiterungen, unter anderem für 2D-Cues.

---

##  3. <a name='Rollevonexperimental_designe.py'></a>Rolle von `experimental_designe.py`

`experimental_designe.py` ist der Einstiegspunkt für neue Experimente. Die Datei übernimmt:

- Definition des experimentellen Designs
- Aufbereitung der Eingabedaten
- Initialisierung des COIN-Modells
- Ausführung der Simulation
- optionale Zusatzplots

Die eigentliche Modelllogik liegt in `coin.py`.

---

##  4. <a name='Experimentdefinition'></a>Experimentdefinition

Das Experiment wird über eine Liste von Segmenten beschrieben. Ein Segment hat die Form:

```python
{
    "name": "baseline_1",
    "length": 60,
    "perturbation_type": "constant",
    "perturbation_params": {"value": 0.0},
    "cue": 0,
    "feedback": True,
},
````

###  4.1. <a name='BedeutungderEintrge'></a>Bedeutung der Einträge

* **`name`**: Bezeichnung des Segments
* **`length`**: Anzahl der Trials
* **`perturbation_type`** Form der innerhalb des Segments angewendeten Perturbation. Aktuell vorgesehen sind: 
* - `constant`: konstante Perturbation über alle Trials 
* - `linear`: lineare Veränderung zwischen Start- und Endwert 
* **`perturbation_params`** Parameterisierung der Perturbation: 
* - bei `constant`: `{"value": ...}` 
* - bei `linear`: `{"start": ..., "end": ...}`
* **`cue`**: Cue-Zuordnung des Segments. Dieser Wert wird für alle Trials des Blocks gesetzt (0 für den ersten cue, 1 für den zweiten usw.).
* **`feedback`**: Feedback pro Trial (`True`, `False`)

Die Funktion `build_experiment_from_segments(...)` erzeugt daraus die Arrays für das COIN-Modell.
Trials ohne Feedback werden in `coin_perturbations` als `NaN` kodiert.

---

##  5. <a name='Modellkonfiguration'></a>Modellkonfiguration

Das Modell wird direkt über den Konstruktor von `COIN(...)` konfiguriert. Wichtige Parameter sind unter anderem:

* Rauschparameter (`sigma_process_noise`, `sigma_sensory_noise`, `sigma_motor_noise`)
* Priors für Retention und Drift
* Hyperparameter für Kontext- und Cue-Inferenz
* Anzahl der `runs` und `particles`
* aktivierte Plotoptionen

Beispiel:

```python
coin_model = COIN(
    perturbations=exp_data["coin_perturbations"],
    cues=exp_data["cues_coin"],
    runs=5,
    particles=200,
    fig_dir="figures",
    plot_predicted_probabilities=True,
    plot_state_given_context=True,
    plot_responsibilities=True,
    plot_state_feedback=True,
    plot_state=True,
)
```

---

##  6. <a name='Plots'></a>Plots

Viele Standardplots werden direkt in `coin.py` erzeugt. Dazu gehören unter anderem:

* vorhergesagte Kontextwahrscheinlichkeiten
* Zustandsverteilungen pro Kontext
* Responsibilities
* State-Feedback
* Zustandsverteilungen

Zusätzliche Plots, die nicht durch `coin.py` abgedeckt sind, können in `experimental_designe.py` ergänzt werden, zum Beispiel über `plot_observations(...)`.

---

##  7. <a name='Ausfhren'></a>Ausführen

Starte das das Skript über den *Play-Button* oben rechts. Die erzeugten Abbildungen werden im Ordner `figures/` gespeichert.

##  8. <a name='BentigtePython-Pakete'></a>Benötigte Python-Pakete

Für die Ausführung des Projekts werden folgende Python-Pakete benötigt:

- numpy
- matplotlib
- scipy
- tqdm