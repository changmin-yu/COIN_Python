#testet auf
#funktionierende normalisierung
#ob die shapes konsistent sind
#ob die cues einen exten effekt habe




import numpy as np
from coin_two_dimensional import COIN

def run_model(pert, cues, seed=0):
    np.random.seed(seed)
    m = COIN(
        perturbations=pert,
        cues=cues,
        runs=1,
        max_cores=1,
        particles=50,
        max_contexts=5,
        store=["predicted_probabilities", "responsibilities", "state_feedback", "motor_output"],
        # alle plot flags False lassen
    )
    return m.simulate_coin()

def main():
    T = 50
    pert = np.zeros(T)
    pert[10:20] = 0.2
    pert[30:40] = -0.2
    pert[[5, 25]] = np.nan

    cues = np.zeros((T, 2), dtype=int)
    cues[:, 0] = np.arange(T) % 3
    cues[:, 1] = np.arange(T) % 2

    # 1) Lauf MIT cues
    S = run_model(pert, cues, seed=0)
    pred = S["runs"][0]["predicted_probabilities"]  # (C+1, P, T)
    resp = S["runs"][0]["responsibilities"]

    s = np.sum(pred, axis=0)  # (P, T)
    print("min/max sum over contexts:", np.nanmin(s), np.nanmax(s))
    print("pred shape:", pred.shape)
    print("resp shape:", resp.shape)
    print("keys stored:", S["runs"][0].keys())

    # 2) Vergleich: MIT vs OHNE cues (gleicher Seed!)
    S1 = run_model(pert, cues, seed=0)
    S2 = run_model(pert, None, seed=0)

    pred1 = S1["runs"][0]["predicted_probabilities"]
    pred2 = S2["runs"][0]["predicted_probabilities"]

    print("mean abs diff (with cues vs without cues):", np.mean(np.abs(pred1 - pred2)))

    print("done")
    return S

if __name__ == "__main__":
    main()



####testet folgendes, respektive wurde folgendes getestet:
# keine NaNs durch 0/0 Normalisierung
# Wahrscheinlichkeiten sauber normiert
# cues veränder das Verhalten
# outpu:
#(venv) PS C:\Users\iseli\uni\Master\Masterarbeit\NI_COIN_Python> & C:/Users/iseli/uni/Master/Masterarbeit/NI_COIN_Python/venv/Scripts/python.exe c:/Users/iseli/uni/Master/Masterarbeit/NI_COIN_Python/tes_coin_2d.py
#Cues have been numbered according to the order they were presented in the experiments.
#Cues have been numbered according to the order they were presented in the experiments.
#Simulting the COIN model
#100%|█████████████████████████████████| 1/1 [00:00<00:00,  1.36it/s] 
#min/max sum over contexts: 0.9999999999999998 1.0000000000000002     
#pred shape: (6, 50, 50)
#resp shape: (6, 50, 50)
#keys stored: dict_keys(['predicted_probabilities', 'responsibilities', 'state_feedback', 'motor_output'])
#Simulting the COIN model
#100%|█████████████████████████████████| 1/1 [00:00<00:00,  1.38it/s] 
#Simulting the COIN model
#100%|█████████████████████████████████| 1/1 [00:00<00:00,  2.42it/s] 
#mean abs diff (with cues vs without cues): 0.10315639255645176       
#done
#(venv) PS C:\Users\iseli\uni\Master\Masterarbeit\NI_COIN_Python> 