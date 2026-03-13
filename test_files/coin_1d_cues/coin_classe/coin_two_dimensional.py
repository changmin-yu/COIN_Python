"""
Copyright (c) 2024 Changmin Yu

This file is part of COIN_Python.

COIN_Python is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

COIN_Python is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with COIN_Python. If not, see <https://www.gnu.org/licenses/>.
"""


from typing import Optional, List, Dict, Any

import os

import numpy as np

from scipy.stats import norm

from itertools import permutations
from math import factorial

import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap

from tqdm import trange

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from utils.general_utils import (
    sample_num_tables_CRF, 
    per_slice_invert, 
    per_slice_multiply, 
    log_sum_exp, 
    systematic_resampling, 
    check_cue_labels,
    randnumtable_array, 
)
from utils.distribution_utils import (
    random_dirichlet, 
    stationary_distribution, 
    random_truncated_bivariate_normal, 
    random_univariate_normal, 
    random_binomial, 
    random_dirichlet_fast, 
)


class COIN:
    """
    params:
        core parameters
            sigma_process_noise (float): standard deviation of process noise;
            sigma_sensory_noise (float): standard deviation of sensory noise;
            sigma_motor_noise (float): standard deviation of motor noise
            prior_mean_retention (float): prior mean of retention
            prior_precision_retention (float): prior precision of retention
            prior_precision_drift (float): prior precision of drift
            gamma_context (float): gamma hyperparameter of the CRF for the context transitions
            alpha_context (float): alpha hyperparameter of the CRF for the context transitions
            rho_context (float): rho (normalised self-transition) hyperparameter of the CRF for the context transitions
        parameters if cues are present
            gamma_cue (float): gamma hyperparmeter of the CRF for the cue emissions
            alpha_cue (float): alpha hyperparmeter of the CRF for the cue emissions
        parameters if inferring bias
            infer_bias (bool): infer the measurement bias
            prior_precision_bias (float): precision of the prior of measurement bias
        paradigm
            perturbations (np.ndarray): vector of perturbations (use nan on channel trials)
            cues (np.ndarray): vector of sensory cues
            stationary_trials (List[int]): trials on which to set the predicted probabilities to the stationary probabilities (e.g., following a working memory task)
        runs
            runs (int): number of runs, each conditioned on a different state feedback sequence
        parallel processing of runs
            max_cores (int): maximum number of CPU cores available (0 implements serial processing of runs)
        model implementation
            particles (int): number of particles
            max_contexts (int): maximum number of contexts that can be instantiated
        measured adaptation data
            adaptation (np.ndarray): vector of adaptation data (use nan on trials where adaptation was not measured)
        store
            store (List[str]): variables to store
        evaluation inputs
            retention_values (np.ndarray): values at which to evaluate p(retention)
            drift_values (np.ndarray): values at which to evaluate p(drift)
            state_values (np.ndarray): values at which to evaluate p(state)
            bias_values (np.ndarray): values at which to evaluate p(bias)
            state_feedback_values (np.ndarray): values at which to evaluate p(state_feedback)
        plotting flags
            plot_state_given_context (bool): plot state|context distrbution (predicted state distribution for each context)
            plot_predicted_probabilities (bool): plot predicted probabilities
            plot_responsibilities (bool): plot responsibilities
            plot_stationary_probabilities (bool): plot stationary probabilities
            plot_retention_given_context (bool): plot retention|context distribution
            plot_drift_given_context (bool): plot drift|context distribution
            plot_bias_given_context (bool): plot bias_given_context distribution
            plot_global_transition_probabilities (bool): plot global transition probabilities
            plot_local_transition_probabilities (bool): plot local transition probabilities
            plot_global_cue_probabilities (bool): plot global cue probabilities
            plot_local_cue_probabilities (bool): plot local cue probabilities
            plot_state (bool): plot state (overall predicted state distribution)
            plot_average_state (bool): plot average state (mean of overall predicted state distribution)
            plot_bias (bool):  plot bias distribution (average bias distribution across contexts)
            plot_average_bias (bool): plot average bias (mean of the average bias distribution across contexts)
            plot_state_feedback (bool): plot predicted state feedback distribution (average state feedback distribution across contexts)
            plot_explicit_component (bool): plot explicit component of learning
            plot_implicit_component (bool): plot implicit component learning TODO: what is this?
            plot_Kalman_gain_given_cstar1 (bool): plot Kalman_gain|context with highest responsibility on current trial (cstar1)
            plot_predicted_probability_cstar1 (bool): plot predicted probability of contextwith highest responsibility on current trial (cstar1)
            plot_state_given_cstar1 (bool): plot state|context with highest responsibility on current trial (cstar1)
            plot_Kalman_gain_given_cstar2 (bool): plot Kalman_gain|context with highest predicted probability on next trial (cstar2)
            plot_state_given_cstar2 (bool): plot state|context with highest predicted probability on next trial (cstar2)
            plot_predicted_probability_cstar3 (bool): plot predicted probability of context with highest predicted probability on current trial (cstar3)
            plot_state_given_cstar3 (bool): plot state|context with highest predicted probability on current trial (cstar3)
        figure directory
            fig_dir (str): base directory to save figures
    """
    
    def __init__(
        self, 
        sigma_process_noise: float = 0.0089, 
        sigma_sensory_noise: float = 0.03, 
        sigma_motor_noise: float = 0.0182, 
        prior_mean_retention: float = 0.9425, 
        prior_precision_retention: float = 837.1 ** 2, 
        prior_precision_drift: float = 1.2227e3 ** 2, 
        gamma_context: float = 0.1, 
        alpha_context: float = 8.955, 
        rho_context: float = 0.2501, 
        gamma_cue: float=  0.1, 
        alpha_cue: float = 25, 
        infer_bias: bool = False, 
        prior_precision_bias: float = 70 ** 2, 
        # paradigm
        perturbations: Optional[np.ndarray] = None, 
        cues: Optional[np.ndarray] = None, 
        stationary_trials: List[int] = [], 
        # runs
        runs: int = 1, 
        # parllel processing
        max_cores: int = 1, 
        # model implementation
        particles: int = 100, 
        max_contexts: int = 10, 
        # measured adaptation
        adaptation: Optional[np.ndarray] = None, 
        # store
        store: List[str] = ["state_feedback", "motor_output"], 
        # evaluation
        retention_values: Optional[np.ndarray] = None, 
        drift_values: Optional[np.ndarray] = None, 
        state_values: Optional[np.ndarray] = None, 
        bias_values: Optional[np.ndarray] = None, 
        state_feedback_values: Optional[np.ndarray] = None, 
        # plot flags
        plot_state_given_context: bool = False, 
        plot_predicted_probabilities: bool = False, 
        plot_responsibilities: bool = False, 
        plot_stationary_probabilities: bool = False, 
        plot_retention_given_context: bool = False, 
        plot_drift_given_context: bool = False, 
        plot_bias_given_context: bool = False, 
        plot_global_transition_probabilities: bool = False, 
        plot_local_transition_probabilities: bool = False, 
        plot_global_cue_probabilities: bool = False, 
        plot_local_cue_probabilities: bool = False, 
        plot_state: bool = False, 
        plot_average_state: bool = False, 
        plot_bias: bool = False, 
        plot_average_bias: bool = False, 
        plot_state_feedback: bool = False, 
        plot_explicit_component: bool = False, 
        plot_implicit_component: bool = False, 
        plot_Kalman_gain_given_cstar1: bool = False, 
        plot_predicted_probability_cstar1: bool = False, 
        plot_state_given_cstar1: bool = False, 
        plot_Kalman_gain_given_cstar2: bool = False, 
        plot_state_given_cstar2: bool = False, 
        plot_predicted_probability_cstar3: bool = False, 
        plot_state_given_cstar3: bool = False, 
        # figure directory
        fig_dir: Optional[str] = None, 
        # misc
        sample_crf_stirling: bool = True, 
        simple_sampling: bool = False, 
    ):
        self.sigma_process_noise = sigma_process_noise # sigma_q (eq. 3)
        self.sigma_sensory_noise = sigma_sensory_noise # sigma_r (eq. 5)
        self.sigma_motor_noise = sigma_motor_noise # sigma_u
        self.prior_mean_retention = prior_mean_retention # mu_a (eq. 10)
        self.prior_precision_retention = prior_precision_retention # 1/sigma_a^2 (eq. 10)
        self.prior_precision_drift = prior_precision_drift # 1 / sigma_d^2 (eq. 10)
        self.gamma_context = gamma_context # gamma (eq. 7)
        self.alpha_context = alpha_context # alpha (eq. 8)
        self.rho_context = rho_context # self-transition bias (eq. S10)
        self.gamma_cue = gamma_cue # gamma_e (eq. 9)
        self.alpha_cue = alpha_cue # alpha_e (eq. 9)
        self.infer_bias = infer_bias # infer context-specific bias in modelling visuomotor learning
        self.prior_precision_bias = prior_precision_bias # 1/sigma_b^2 (eq. 20)
        
        self.perturbations = perturbations
        self.cues = cues
        self.stationary_trials = stationary_trials
        
        self.runs = runs
        
        self.max_cores = max_cores
        
        self.particles = particles # number of particles
        self.max_contexts = max_contexts # maximum number of contexts that can be instantiated
        
        self.adaptation = adaptation # measured adaptation data
        
        self.store = store
        
        self.plot_state_given_context = plot_state_given_context
        self.plot_predicted_probabilities = plot_predicted_probabilities
        self.plot_responsibilities = plot_responsibilities
        self.plot_stationary_probabilities = plot_stationary_probabilities
        self.plot_retention_given_context = plot_retention_given_context
        self.plot_drift_given_context = plot_drift_given_context
        self.plot_bias_given_context = plot_bias_given_context
        self.plot_global_transition_probabilities = plot_global_transition_probabilities
        self.plot_local_transition_probabilities = plot_local_transition_probabilities
        self.plot_global_cue_probabilities = plot_global_cue_probabilities
        self.plot_local_cue_probabilities = plot_local_cue_probabilities
        self.plot_state = plot_state
        self.plot_average_state = plot_average_state
        self.plot_bias = plot_bias
        self.plot_average_bias = plot_average_bias
        self.plot_state_feedback = plot_state_feedback
        self.plot_explicit_component = plot_explicit_component # explicit vs implicit learning (Extended figure 9)
        self.plot_implicit_component = plot_implicit_component
        self.plot_Kalman_gain_given_cstar1 = plot_Kalman_gain_given_cstar1 # cstar1 indicates context with highest responsibility
        self.plot_predicted_probability_cstar1 = plot_predicted_probability_cstar1
        self.plot_state_given_cstar1 = plot_state_given_cstar1
        self.plot_Kalman_gain_given_cstar2 = plot_Kalman_gain_given_cstar2 # cstar2 indicates context with higest predicted probability on next trial
        self.plot_state_given_cstar2 = plot_state_given_cstar2
        self.plot_predicted_probability_cstar3 = plot_predicted_probability_cstar3 # cstar3 indicates context with highest predicted probability on current trial
        self.plot_state_given_cstar3 = plot_state_given_cstar3
        
        # for plotting
        self.retention_values = retention_values
        self.drift_values = drift_values
        self.state_values = state_values
        self.bias_values = bias_values
        self.state_feedback_values = state_feedback_values
        
        if fig_dir is None:
            fig_dir = "figures/"
        self.fig_dir = fig_dir
        os.makedirs(self.fig_dir, exist_ok=True)
        
        self.sample_crf_stirling = sample_crf_stirling
        self.simple_sampling = simple_sampling
        
    def _worker_main_loop(self, trials: np.ndarray):
        return self.coin_generative_main_loop(trials)["stored"]
        
    def simulate_coin(self):
        assert self.perturbations is not None, "perturbations unfound!"
        
        if self.cues is not None:
            cues = np.asarray(self.cues)

            # Backwards compatible: (T,) -> (T,2)
            if cues.ndim == 1:
                cues = np.stack([cues, np.zeros_like(cues)], axis=1)
            elif cues.ndim == 2 and cues.shape[1] == 2:
                pass
            else:
                raise ValueError("cues must have shape (T,) or (T,2)")

            # check labels per cue-channel (A and B)
            cues[:, 0] = check_cue_labels(cues[:, 0], self.perturbations)
            cues[:, 1] = check_cue_labels(cues[:, 1], self.perturbations)

            self.cues = cues

        temp = []
        
        # set the store property based on the plot flags
        self.set_store_property_for_plots()
        
        # number of trials
        num_trials = len(self.perturbations)
        
        if (self.adaptation is None) or (len(self.adaptation) == 0):
            trials = np.arange(num_trials)
            
            print("Simulting the COIN model")
            
            # with multiprocessing.Pool(processes=self.max_cores) as pool:
            #     results = pool.map(parallel_coin_generative_main_loop, range(self.runs))
            # temp = results
            if self.max_cores > 1:
                with ProcessPoolExecutor(max_workers=self.max_cores, mp_context=mp.get_context("spawn")) as ex:
                    temp = list(
                        ex.map(
                            self._worker_main_loop, [trials] * self.runs
                        )
                    )
            else:
                with trange(self.runs, dynamic_ncols=True) as pbar:
                    for n in pbar:
                        coin_state = self.coin_generative_main_loop(trials)
                        temp.append(coin_state["stored"])

            w = np.ones(self.runs) / self.runs
            
        else:
            if len(self.adaptation) != len(self.perturbations):
                raise ValueError("Property ``adaptation'' should be a vector with one element per trial (use nan on trials where adaptation is not measured).")

            coin_state_in = {i: None for i in range(self.runs)}
            coin_state_out = {i: None for i in range(self.runs)}
            
            w = np.ones((self.runs, )) / self.runs
            
            # effective sample size threshold for resampling
            ESS_threshold = 0.5 * self.runs
            
            # trials on which adaptation is measured
            adaptation_trials = np.where(~np.isnan(self.adaptation))[0]
            
            # simulate trials in between trials on which adaptation was measured
            for i in range(len(adaptation_trials)):
                print(i)
                if i == 0:
                    trials = np.arange(adaptation_trials[i]+1)
                    print(f"Simulating the COIN model from trial 0 to trial {adaptation_trials[i]}")
                else:
                    trials = np.arange(adaptation_trials[i-1]+1, adaptation_trials[i]+1)
                    print(f"Simulating the COIN model from trial {adaptation_trials[i-1]+1} to trial {adaptation_trials[i]}")
                    
                for n in range(self.runs):
                    if i == 0:
                        coin_state_out[i] = self.coin_generative_main_loop(trials)
                    else:
                        coin_state_out[i] = self.coin_generative_main_loop(trials, coin_state_in[i])
                
                # calculate the log-likelihood
                log_likelihood = np.zeros((self.runs, ))
                for n in range(self.runs):
                    model_error = coin_state_out[n]["stored"]["motor_output"][adaptation_trials[i]] - self.adaptation[adaptation_trials[i]]
                    log_likelihood[n] = -np.log(2 * np.pi * np.square(self.sigma_motor_noise)) - \
                        np.square(model_error / self.sigma_motor_noise) / 2
                    
                # update weights and normalise
                l_w = log_likelihood + np.log(w)
                l_w = l_w - log_sum_exp(l_w, axis=1) # TODO: check this!
                w = np.exp(l_w)
                
                # calculate effect sample size
                ESS = 1 / np.sum(np.square(w))
                
                # if the effective sample size falls below threshold, resample
                if ESS < ESS_threshold:
                    print(f"Effect sample size = {ESS:.1f}, run resampling")
                    inds_resampled = systematic_resampling(w)
                    for n in range(self.runs):
                        coin_state_in[n] = coin_state_out[inds_resampled[n]]
                    w = np.ones((self.runs, )) / self.runs
                else:
                    print(f"Effective sample size = {ESS:.1f}")
                    coin_state_in = coin_state_out
                
            if adaptation_trials[-1] == (num_trials - 1):
                for n in range(self.runs):
                    temp.append(coin_state_in[n]["stored"])
            elif adaptation_trials[-1] < (num_trials - 1):
                print(f"Simulating COIN model from trial {adaptation_trials[-1]+1} to trial {num_trials}")
                
                trials = np.arange(adaptation_trials[-1]+1, num_trials)
                
                for n in range(self.runs):
                    temp.append(self.coin_generative_main_loop(trials, coin_state_in[n])["stored"])
        
        S = {}
        S["runs"] = {}
        
        for n in range(self.runs):
            S["runs"][n] = temp[n]
        S["weights"] = w
        S["properties"] = self
        
        properties = list(self.__dict__.keys())
        for i in range(len(properties)):
            if "plot" in properties[i]:
                if self.__dict__[properties[i]]:
                    S["plots"] = self.plot_coin(S)
                    break
        
        return S    
        
    def coin_generative_main_loop(self, trials: int, coin_state: Optional[Dict[str, Any]]=None):
        if trials[0] == 0:
            coin_state = self.initialise_coin()
        for trial in trials:
            coin_state["trial"] = trial
            coin_state = self.predict_context(coin_state)
            coin_state = self.predict_states(coin_state)
            coin_state = self.predict_state_feedback(coin_state)
            coin_state = self.resample_particles(coin_state)
            coin_state = self.sample_context(coin_state)
            coin_state = self.update_belief_about_states(coin_state)
            coin_state = self.sample_states(coin_state)
            coin_state = self.update_sufficient_statistics_for_parameters(coin_state)
            coin_state = self.sample_parameters(coin_state)
            coin_state = self.store_variables(coin_state)
        
        return coin_state
    
    def initialise_coin(self):
        coin_state = {}
        
        # number of trials
        coin_state["num_trials"] = len(self.perturbations)
        
        # is state feedback observed or not
        coin_state["feedback_observed"] = np.ones((len(self.perturbations), ))
        coin_state["feedback_observed"][np.isnan(self.perturbations)] = 0
        
        # self-transition bias
        coin_state["kappa"] = self.alpha_context * self.rho_context / (1 - self.rho_context) # (eq. S10)
        
        # observation noise standard deviation
        coin_state["sigma_observation_noise"] = np.sqrt(self.sigma_sensory_noise ** 2 + self.sigma_motor_noise ** 2)
        
        # matrix of context-dependent observation vectors
        coin_state["H"] = np.eye(self.max_contexts + 1)
        
        # current trial
        coin_state["trial"] = 0
        
        # number of contexts instantiated so far
        coin_state["C"] = np.zeros((self.particles, ), dtype=int)
        
        # context transition counts
        coin_state["n_context"] = np.zeros((self.max_contexts + 1, self.max_contexts + 1, self.particles), dtype=int)
        
        # sampled context (use 1-indexing for contexts)
        coin_state["context"] = np.ones((self.particles, ), dtype=int)
        
        # do cues exist?
        if self.cues is None:
            coin_state["cues_exist"] = 0
        else:
            coin_state["cues_exist"] = 1

            # cues are (T,2): channel A and B
            max_a = int(np.max(self.cues[:, 0]))
            max_b = int(np.max(self.cues[:, 1]))

            coin_state["Q_a"] = 0
            coin_state["Q_b"] = 0

            # cue emission counts per channel
            coin_state["n_cue_a"] = np.zeros((self.max_contexts + 1, max_a + 1, self.particles), dtype=int)
            coin_state["n_cue_b"] = np.zeros((self.max_contexts + 1, max_b + 1, self.particles), dtype=int)

                    
        # sufficient statistics for the parameters of the state dynamics function
        coin_state["dynamics_ss_1"] = np.zeros((self.max_contexts + 1, self.particles, 2))
        coin_state["dynamics_ss_2"] = np.zeros((self.max_contexts + 1, self.particles, 2, 2))
                
        # sufficient statistics for the parameters of the observation function (if inferring bias)
        coin_state["bias_ss_1"] = np.zeros((self.max_contexts + 1, self.particles))
        coin_state["bias_ss_2"] = np.zeros((self.max_contexts + 1, self.particles))
                
        # sample parameters from the prior
        coin_state = self.sample_parameters(coin_state)
                
        # mean and variance of state (stationary distribution)
        coin_state["state_filtered_mean"] = coin_state["drift"] / (1 - coin_state["retention"]) # (eq. 4)
        coin_state["state_filtered_var"] = (self.sigma_process_noise ** 2) / (1 - np.square(coin_state["retention"]))
                
        return coin_state
    
    def predict_context(self, coin_state: Dict[str, Any]):
        # re-initialise the context probabilities to their stationary values if it gets erased
        if coin_state["trial"] in self.stationary_trials:
            for p in range(self.particles):
                C = np.sum(coin_state["local_transition_matrix"][:, 0, p] > 0)
                transmat = coin_state["local_transition_matrix"][:C, :C, p]
                coin_state["prior_probabilities"][:C, p] = stationary_distribution(transmat)
        else:
            inds_1 = np.tile(coin_state["context"][None], (self.max_contexts+1, 1)) - 1 # for indexing
            inds_2 = np.tile(np.arange(self.max_contexts+1)[None], (self.particles, 1)).T
            inds_3 = np.tile(np.arange(self.particles)[None], (self.max_contexts+1, 1))
            
            if self.simple_sampling:
                coin_state["prior_probabilities"] = coin_state["local_transition_matrix"][inds_1, inds_2, inds_3].reshape(
                    self.max_contexts+1, self.particles
                )
            else:
                prior_probabilities = np.zeros((self.max_contexts+1, self.particles))
                for i in range(self.max_contexts+1):
                    for j in range(self.particles):
                        prior_probabilities[i, j] = coin_state["local_transition_matrix"][
                            inds_1[i, j], inds_2[i, j], inds_3[i, j], 
                        ]
                
                coin_state["prior_probabilities"] = prior_probabilities

        if coin_state["cues_exist"]:
            # cues are (T,2): qa, qb
            qa = int(self.cues[coin_state["trial"], 0])
            qb = int(self.cues[coin_state["trial"], 1])

            inds_ctx = np.tile(np.arange(self.max_contexts + 1)[None], (self.particles, 1)).T
            inds_p = np.tile(np.arange(self.particles)[None], (self.max_contexts + 1, 1))

            # --- channel A likelihood P(qa | c) ---
            inds_a = np.ones((self.max_contexts + 1, self.particles), dtype=int) * qa
            if self.simple_sampling:
                cue_prob_a = coin_state["local_cue_matrix_a"][inds_ctx, inds_a, inds_p].reshape(
                    self.max_contexts + 1, self.particles
                )
            else:
                cue_prob_a = np.zeros((self.max_contexts + 1, self.particles))
                for i in range(self.max_contexts + 1):
                    for j in range(self.particles):
                        cue_prob_a[i, j] = coin_state["local_cue_matrix_a"][
                            inds_ctx[i, j], inds_a[i, j], inds_p[i, j]
                        ]

            # --- channel B likelihood P(qb | c) ---
            inds_b = np.ones((self.max_contexts + 1, self.particles), dtype=int) * qb
            if self.simple_sampling:
                cue_prob_b = coin_state["local_cue_matrix_b"][inds_ctx, inds_b, inds_p].reshape(
                    self.max_contexts + 1, self.particles
                )
            else:
                cue_prob_b = np.zeros((self.max_contexts + 1, self.particles))
                for i in range(self.max_contexts + 1):
                    for j in range(self.particles):
                        cue_prob_b[i, j] = coin_state["local_cue_matrix_b"][
                            inds_ctx[i, j], inds_b[i, j], inds_p[i, j]
                        ]

            # store (optional but useful for debugging)
            coin_state["cue_probabilities_a"] = cue_prob_a
            coin_state["cue_probabilities_b"] = cue_prob_b

            # combined cue likelihood
            coin_state["cue_probabilities"] = cue_prob_a * cue_prob_b

            # posterior predictive over contexts
            coin_state["predicted_probabilities"] = coin_state["prior_probabilities"] * coin_state["cue_probabilities"]

            den = np.sum(coin_state["predicted_probabilities"], axis=0, keepdims=True)  # (1, particles)

            # falls eine Particle-Spalte komplett 0 ist -> fallback auf prior
            zero = (den == 0)
            if np.any(zero):
                # zero hat shape (1, particles) -> wir brauchen boolean-index pro particle:
                z = zero[0]
                coin_state["predicted_probabilities"][:, z] = coin_state["prior_probabilities"][:, z]
                den[:, z] = np.sum(coin_state["predicted_probabilities"][:, z], axis=0, keepdims=True)

            coin_state["predicted_probabilities"] = coin_state["predicted_probabilities"] / den

        else:
            coin_state["predicted_probabilities"] = coin_state["prior_probabilities"]
            
        if "Kalman_gain_given_cstar2" in self.store:
            if coin_state["trial"] > 0:
                max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
                inds = np.arange(self.particles)
                
                kalman_gain = coin_state["Kalman_gains"][max_inds, inds]
                coin_state["Kalman_gain_given_cstar2"] = np.mean(kalman_gain)
                    
        if "state_given_cstar2" in self.store:
            if coin_state["trial"] > 0:
                max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
                inds = np.arange(self.particles)
                
                state = coin_state["state_mean"][max_inds, inds]
                coin_state["state_given_cstar2"] = np.mean(state)
        
        if "predicted_probability_cstar3" in self.store:
            coin_state["predicted_probability_cstar3"] = np.mean(np.max(coin_state["predicted_probabilities"], axis=0))
        
        return coin_state
    
    def predict_states(self, coin_state: Dict[str, Any]):
        # propagate states (Equation 3)
        coin_state["state_mean"] = coin_state["retention"] * coin_state["state_filtered_mean"] + coin_state["drift"]
        # TODO: verify if we need to add the variance associated with the drift
        coin_state["state_var"] = np.square(coin_state["retention"]) * coin_state["state_filtered_var"] + np.square(self.sigma_process_noise) # + 1 / self.prior_precision_drift
        
        # index of novel states
        inds_1 = coin_state["C"] # TODO: check if this is correct now that we are initialising contexts from 1
        inds_2 = np.arange(self.particles)
        
        # novel states are initialised to follow the stationary distribution (under Gaussian LDS)
        coin_state["state_mean"][inds_1, inds_2] = coin_state["drift"][inds_1, inds_2] / (1 - coin_state["retention"][inds_1, inds_2])
        coin_state["state_var"][inds_1, inds_2] = np.square(self.sigma_process_noise) / (1 - np.square(coin_state["retention"][inds_1, inds_2]))
        
        # predict state (marginalise over contexts and particles)
        # mean of state distribution
        coin_state["average_state"] = np.sum(coin_state["predicted_probabilities"] * coin_state["state_mean"]) / self.particles
        
        if "explicit" in self.store:
            # given posterior distribution.
            if coin_state["trial"] == 0:
                coin_state["explicit"] = np.mean(coin_state["state_mean"][0, :])
            else:
                max_inds = np.argmax(coin_state["responsibilities"], axis=0)
                inds = np.arange(self.particles)
                state_mean = coin_state["state_mean"][max_inds, inds]
                coin_state["explicit"] = np.mean(state_mean)
        
        if "state_given_cstar3" in self.store:
            # given posterior predictive distribution.
            max_inds = np.argmax(coin_state["predicted_probabilities"], axis=0)
            inds = np.arange(self.particles)
            state_mean = coin_state["state_mean"][max_inds, inds]
            coin_state["state_given_cstar3"] = np.mean(state_mean)
        
        return coin_state
    
    def predict_state_feedback(self, coin_state: Dict[str, Any]):
        # predict state feedback for each context (potential non-trivial context-specific bias term in visuo-motor tasks) (eq. 19)
        coin_state["state_feedback_mean"] = coin_state["state_mean"]
        if "bias" in coin_state:
            coin_state["state_feedback_mean"] += coin_state["bias"]
        
        # variance of state feedback prediction for each context
        coin_state["state_feedback_var"] = coin_state["state_var"] + np.square(coin_state["sigma_observation_noise"])
        if "bias" in coin_state:
            coin_state["state_feedback_var"] += 1 / self.prior_precision_bias # (eq. 19)
        
        coin_state = self.compute_marginal_distribution(coin_state)
        
        # predict marginalised state feedback (marginalise over contexts and particles)
        # mean of the distribution
        coin_state["motor_output"] = np.sum(coin_state["predicted_probabilities"] * coin_state["state_feedback_mean"]) / self.particles
        
        if "implicit" in self.store:
            coin_state["implicit"] = coin_state["motor_output"] - coin_state["average_state"]
        
        # sensnory and motor noise
        coin_state["sensory_noise"] = self.sigma_sensory_noise * np.random.randn()
        coin_state["motor_noise"] = self.sigma_motor_noise * np.random.randn()
        
        # state feedback
        coin_state["state_feedback"] = self.perturbations[coin_state["trial"]] + coin_state["sensory_noise"] + coin_state["motor_noise"]
        
        # state feedback prediction error
        coin_state["prediction_error"] = coin_state["state_feedback"] - coin_state["state_feedback_mean"]
        
        return coin_state
    
    def resample_particles(self, coin_state: Dict[str, Any]):
        # p(y_t|x_t, c_t)
        coin_state["probability_state_feedback"] = norm(coin_state["state_feedback_mean"], np.sqrt(coin_state["state_feedback_var"])).pdf(coin_state["state_feedback"])
        
        eps = 1e-300
        coin_state["prior_probabilities"] = np.clip(coin_state["prior_probabilities"], eps, 1.0)
        coin_state["probability_state_feedback"] = np.clip(coin_state["probability_state_feedback"], eps, None)
        if coin_state.get("cues_exist", 0):
            coin_state["cue_probabilities_a"] = np.clip(coin_state["cue_probabilities_a"], eps, 1.0)
            coin_state["cue_probabilities_b"] = np.clip(coin_state["cue_probabilities_b"], eps, 1.0)
            coin_state["cue_probabilities"] = np.clip(coin_state["cue_probabilities"], eps, 1.0)

        if coin_state["feedback_observed"][coin_state["trial"]]:
            p_c = np.log(coin_state["prior_probabilities"]) + np.log(coin_state["probability_state_feedback"])
            if coin_state["cues_exist"]:
                p_c += np.log(coin_state["cue_probabilities"])
        else:
            p_c = np.log(coin_state["prior_probabilities"])
            if coin_state["cues_exist"]:
                p_c += np.log(coin_state["cue_probabilities"])
        
        log_weights = log_sum_exp(p_c, axis=0) # log p(y_t, q_t) (marginalise out contexts)

        p_c = p_c - log_weights # log p(c_t|y_t, q_t)
        
        # weights for resampling
        w = np.exp(log_weights - log_sum_exp(log_weights.T, axis=0))
        
        # draw indices of particles to propagate
        if coin_state["feedback_observed"][coin_state["trial"]] or coin_state["cues_exist"]:
            coin_state["inds_resampled"] = systematic_resampling(w)
        else:
            coin_state["inds_resampled"] = np.arange(self.particles)
        
        # store variables of the predictive distributions (optional)
        # these variables are stored before resampling (so that they do not depend on the current state feedback)
        variables_stored_before_resampling = [
            "predicted_probabilities", 
            "state_feedback_mean", 
            "state_feedback_var", 
            "state_mean", 
            "state_var", 
            "Kalman_gain_given_cstar2", 
            "state_given_cstar2", 
        ]
        
        for i in range(len(self.store)):
            variable = self.store[i]
            if (variable in variables_stored_before_resampling) and (variable in coin_state):
                coin_state = self.store_function(coin_state, variable)
        
        # resample particles
        inds_resampled = coin_state["inds_resampled"]
        
        coin_state["previous_context"] = coin_state["context"][inds_resampled]
        coin_state["prior_probabilities"] = coin_state["prior_probabilities"][:, inds_resampled]
        coin_state["predicted_probabilities"] = coin_state["predicted_probabilities"][:, inds_resampled]
        coin_state["responsibilities"] = np.exp(p_c[:, inds_resampled])
        coin_state["C"] = coin_state["C"][inds_resampled]
        coin_state["state_mean"] = coin_state["state_mean"][:, inds_resampled]
        coin_state["state_var"] = coin_state["state_var"][:, inds_resampled]
        coin_state["prediction_error"] = coin_state["prediction_error"][:, inds_resampled]
        coin_state["state_feedback_var"] = coin_state["state_feedback_var"][:, inds_resampled]
        coin_state["probability_state_feedback"] = coin_state["probability_state_feedback"][:, inds_resampled]
        coin_state["global_transition_probabilities"] = coin_state["global_transition_probabilities"][:, inds_resampled]
        coin_state["n_context"] = coin_state["n_context"][:, :, inds_resampled]
        coin_state["previous_state_filtered_mean"] = coin_state["state_filtered_mean"][:, inds_resampled]
        coin_state["previous_state_filtered_var"] = coin_state["state_filtered_var"][:, inds_resampled]
        
        if coin_state["cues_exist"]:
            coin_state["global_cue_probabilities_a"] = coin_state["global_cue_probabilities_a"][:, inds_resampled]
            coin_state["global_cue_probabilities_b"] = coin_state["global_cue_probabilities_b"][:, inds_resampled]
            coin_state["n_cue_a"] = coin_state["n_cue_a"][:, :, inds_resampled]
            coin_state["n_cue_b"] = coin_state["n_cue_b"][:, :, inds_resampled]
    
        coin_state["retention"] = coin_state["retention"][:, inds_resampled]
        coin_state["drift"] = coin_state["drift"][:, inds_resampled]
        coin_state["dynamics_ss_1"] = coin_state["dynamics_ss_1"][:, inds_resampled, :]
        coin_state["dynamics_ss_2"] = coin_state["dynamics_ss_2"][:, inds_resampled, :, :]
        
        if self.infer_bias:
            coin_state["bias"] = coin_state["bias"][:, inds_resampled]
            coin_state["bias_ss_1"] = coin_state["bias_ss_1"][:, inds_resampled]
            coin_state["bias_ss_2"] = coin_state["bias_ss_2"][:, inds_resampled]
        
        return coin_state
    
    def sample_context(self, coin_state: Dict[str, Any]):
        # sample context
        coin_state["context"] = np.sum(np.random.rand(self.particles) > np.cumsum(coin_state["responsibilities"], axis=0), axis=0) + 1
        
        # increment the context count
        coin_state["p_new_x"] = np.where(coin_state["context"] > coin_state["C"])[0]
        coin_state["p_old_x"] = np.where(coin_state["context"] <= coin_state["C"])[0]
        coin_state["C"][coin_state["p_new_x"]] = coin_state["C"][coin_state["p_new_x"]] + 1
        
        p_beta_x = coin_state["p_new_x"][coin_state["C"][coin_state["p_new_x"]] != self.max_contexts]
        inds = coin_state["context"][p_beta_x] - 1
        
        # sample the next stick-breaking weight
        sb_weight = np.random.beta(1, self.gamma_context * np.ones((len(p_beta_x), )))
        
        # update the global transition distribution
        coin_state["global_transition_probabilities"][inds+1, p_beta_x] = coin_state["global_transition_probabilities"][inds, p_beta_x] * (1 - sb_weight)
        coin_state["global_transition_probabilities"][inds, p_beta_x] = coin_state["global_transition_probabilities"][inds, p_beta_x] * sb_weight
        
        if coin_state["cues_exist"]:
            qa = int(self.cues[coin_state["trial"], 0])
            qb = int(self.cues[coin_state["trial"], 1])

            # ---- channel A novel cue ----
            if qa > coin_state["Q_a"]:
                coin_state["Q_a"] += 1
                sb_weight = np.random.beta(1, self.gamma_cue * np.ones((self.particles, )))
                Q = coin_state["Q_a"]
                coin_state["global_cue_probabilities_a"][Q, np.arange(self.particles)] = \
                    coin_state["global_cue_probabilities_a"][Q-1, np.arange(self.particles)] * (1 - sb_weight)
                coin_state["global_cue_probabilities_a"][Q-1, np.arange(self.particles)] = \
                    coin_state["global_cue_probabilities_a"][Q-1, np.arange(self.particles)] * sb_weight

            # ---- channel B novel cue ----
            if qb > coin_state["Q_b"]:
                coin_state["Q_b"] += 1
                sb_weight = np.random.beta(1, self.gamma_cue * np.ones((self.particles, )))
                Q = coin_state["Q_b"]
                coin_state["global_cue_probabilities_b"][Q, np.arange(self.particles)] = \
                    coin_state["global_cue_probabilities_b"][Q-1, np.arange(self.particles)] * (1 - sb_weight)
                coin_state["global_cue_probabilities_b"][Q-1, np.arange(self.particles)] = \
                    coin_state["global_cue_probabilities_b"][Q-1, np.arange(self.particles)] * sb_weight
                
        return coin_state
    
    def update_belief_about_states(self, coin_state: Dict[str, Any]):
        # algorithm 3 (Kalman filtering)
        coin_state["Kalman_gains"] = coin_state["state_var"] / coin_state["state_feedback_var"]
        if coin_state["feedback_observed"][coin_state["trial"]]:
            coin_state["state_filtered_mean"] = coin_state["state_mean"] + coin_state["Kalman_gains"] * coin_state["prediction_error"] * coin_state["H"][coin_state["context"]-1, :].T
            coin_state["state_filtered_var"] = (1 - coin_state["Kalman_gains"] * coin_state["H"][coin_state["context"]-1, :].T) * coin_state["state_var"]
        else:
            coin_state["state_filtered_mean"] = coin_state["state_mean"]
            coin_state["state_filtered_var"] = coin_state["state_var"]
        
        return coin_state
    
    def sample_states(self, coin_state: Dict[str, Any]):
        n_new_x = len(coin_state["p_new_x"])
        inds_old_x = [coin_state["context"][coin_state["p_old_x"]]-1, coin_state["p_old_x"]]
        inds_new_x = [coin_state["context"][coin_state["p_new_x"]]-1, coin_state["p_new_x"]]
        
        # for states that have been observed before, sample x_{t-1}, then sample x_t given x_{t-1}
        # sample x_{t-1} using a fixed-lag (lag 1) forward-backward smoother
        g = coin_state["retention"] * coin_state["previous_state_filtered_var"] / coin_state["state_var"]
        m = coin_state["previous_state_filtered_mean"] + g * (coin_state["state_filtered_mean"] - coin_state["state_mean"])
        v = coin_state["previous_state_filtered_var"] + g * (coin_state["state_filtered_var"] - coin_state["state_var"]) * g
        # sample from the smoothing posterior distribution
        coin_state["previous_x_dynamics"] = m + np.sqrt(v) * np.random.randn(self.max_contexts+1, self.particles)
        
        # sample x_t conitioned on x_{t-1} and y_t
        if coin_state["feedback_observed"][coin_state["trial"]]:
            w = (coin_state["retention"] * coin_state["previous_x_dynamics"] + coin_state["drift"]) / np.square(self.sigma_process_noise) + \
                coin_state["H"][coin_state["context"]-1, :].T / np.square(coin_state["sigma_observation_noise"]) * (coin_state["state_feedback"] - coin_state["bias"])
            v = 1 / (1 / np.square(self.sigma_process_noise) + coin_state["H"][coin_state["context"]-1, :].T / np.square(coin_state["sigma_observation_noise"])) 
            # TODO: verify if the -1 is correct!
        else:
            w = (coin_state["retention"] * coin_state["previous_x_dynamics"] + coin_state["drift"]) / np.square(self.sigma_process_noise)
            v = 1 / (1 / np.square(self.sigma_process_noise))
        coin_state["x_dynamics"] = v * w + np.sqrt(v) * np.random.randn(self.max_contexts+1, self.particles)
        
        x_sample_novel = coin_state["state_filtered_mean"][inds_new_x[0], inds_new_x[1]] + np.sqrt(coin_state["state_filtered_var"][inds_new_x[0], inds_new_x[1]]) * \
            np.random.randn(n_new_x)
        
        coin_state["x_bias"] = np.concatenate([coin_state["x_dynamics"][inds_old_x[0], inds_old_x[1]], x_sample_novel], axis=-1)
        coin_state["inds_observed"] = [
            np.concatenate([inds_old_x[0], inds_new_x[0]]), 
            np.concatenate([inds_old_x[1], inds_new_x[1]]), 
        ]

        return coin_state
    
    def update_sufficient_statistics_for_parameters(self, coin_state: Dict[str, Any]):
        # update sufficient statistics for the parameters of the global transition probabilities
        coin_state = self.update_sufficient_statistics_global_transition_probabilities(coin_state)
        
        # update sufficient statistics for the parameters of the global cue probabilities
        if coin_state["cues_exist"]:
            coin_state = self.update_sufficient_statistics_global_cue_probabilities(coin_state)
            
        if coin_state["trial"] > 1:
            # update sufficient for the parameters of the state dynamics function
            coin_state = self.update_sufficient_statistics_dynamics(coin_state)
        
        if self.infer_bias and (coin_state["feedback_observed"][coin_state["trial"]]):
            coin_state = self.update_sufficient_statistics_bias(coin_state)
        
        return coin_state
    
    def store_variables(self, coin_state: Dict[str, Any]):
        if "Kalman_gain_given_cstar1" in self.store:
            max_inds = np.argmax(coin_state["responsibilities"], axis=0)
            coin_state["Kalman_gain_given_cstar1"] = np.mean(coin_state["Kalman_gains"][max_inds, np.arange(self.particles)], axis=0)
        
        if "predicted_probability_cstar1" in self.store:
            max_inds = np.argmax(coin_state["responsibilities"], axis=0)
            coin_state["predicted_probability_cstar1"] = np.mean(coin_state["predicted_probabilities"][max_inds, np.arange(self.particles)], axis=0)
        
        if "state_given_cstar1" in self.store:
            max_inds = np.argmax(coin_state["responsibilities"], axis=0)
            coin_state["state_given_cstar1"] = np.mean(coin_state["state_mean"][max_inds, np.arange(self.particles)], axis=0)
        
        variables_stored_before_resampling = [
            "predicted_probabilities", 
            "state_feedback_mean", 
            "state_feedback_var", 
            "state_mean", 
            "state_var", 
            "Kalman_gain_given_cstar2", 
            "state_given_cstar2", 
        ]
        for i in range(len(self.store)):
            variable = self.store[i]
            if variable not in variables_stored_before_resampling:
                coin_state = self.store_function(coin_state, variable)
        
        return coin_state
        
    def sample_parameters(self, coin_state: Dict[str, Any]):
        # sample global transition probabilities
        coin_state = self.sample_global_transition_probabilities(coin_state)
        
        # update local context transition probability matrix
        coin_state = self.update_local_transition_matrix(coin_state)
        
        if coin_state["cues_exist"]:
            # sample global cue probabilities
            coin_state = self.sample_global_cue_probabilities(coin_state)
            
            # update local cue probability matrix
            coin_state = self.update_local_cue_matrix(coin_state)
        
        # sample parameters of the state dynamics function
        coin_state = self.sample_dynamics(coin_state)
        
        # sample parameters of the observation function
        if self.infer_bias:
            coin_state = self.sample_bias(coin_state)
        else:
            coin_state["bias"] = 0

        return coin_state
    
    def sample_global_transition_probabilities(self, coin_state: Dict[str, Any]):
        # global context DP (eq. 7)
        if coin_state["trial"] == 0:
            coin_state["global_transition_probabilities"] = np.zeros((self.max_contexts+1, self.particles))
            coin_state["global_transition_probabilities"][0, :] = 1.
        else:
            # sample the number of tables in restaurant i serving dish j
            if not self.sample_crf_stirling:
                coin_state["m_context"] = randnumtable_array(
                    self.alpha_context * coin_state["global_transition_probabilities"][None] + coin_state["kappa"] * np.eye(self.max_contexts+1)[..., None], 
                    coin_state["n_context"], # (max_contexts+1, max_contexts+1, particles)
                )
            else:
                coin_state["m_context"], _, _, _ = sample_num_tables_CRF(
                    self.alpha_context * coin_state["global_transition_probabilities"][None] + coin_state["kappa"] * np.eye(self.max_contexts+1)[..., None], 
                    coin_state["n_context"], # (max_contexts+1, max_contexts+1, particles)
                )
            
            # sample the number of tables in restaurant i *considering* dish j
            m_context_bar = coin_state["m_context"].astype(float)
            
            if self.rho_context > 0:
                inds_1 = np.tile(np.arange(self.max_contexts+1)[None], (self.particles, 1)).T
                inds_2 = np.tile(np.arange(self.max_contexts+1)[None], (self.particles, 1)).T
                inds_3 = np.tile(np.arange(self.particles)[None], (self.max_contexts+1, 1))
                
                m_context = np.zeros((self.max_contexts+1, self.particles))
                for i in range(self.max_contexts+1):
                    for j in range(self.particles):
                        m_context[i, j] = coin_state["m_context"][inds_1[i, j], inds_2[i, j], inds_3[i, j]]
                
                non_zero_inds_1, non_zero_inds_2 = np.where(m_context != 0)
                
                p = self.rho_context / (self.rho_context + coin_state["global_transition_probabilities"][non_zero_inds_1, non_zero_inds_2] \
                    * (1 - self.rho_context))
                
                inds_1 = inds_1[non_zero_inds_1, non_zero_inds_2]
                inds_2 = inds_2[non_zero_inds_1, non_zero_inds_2]
                inds_3 = inds_3[non_zero_inds_1, non_zero_inds_2]
                
                # removing loyal customers
                if self.simple_sampling:
                    m_context_bar[inds_1, inds_2, inds_3] = coin_state["m_context"][inds_1, inds_2, inds_3] - \
                        np.random.binomial(coin_state["m_context"][inds_1, inds_2, inds_3], p)
                else:
                    m_context_bar[inds_1, inds_2, inds_3] = coin_state["m_context"][inds_1, inds_2, inds_3] - \
                        random_binomial(p, coin_state["m_context"][inds_1, inds_2, inds_3])

            # handling boundary condition
            m_context_bar[0, 0, m_context_bar[0, 0, :] == 0] = 1
            
            # posterior sampling of beta
            inds = np.where(coin_state["C"] != self.max_contexts)[0]
            inds_C = coin_state["C"][inds] # + 1
            global_transition_posterior_dirichlet_param = np.sum(m_context_bar, axis=0)
            for i in range(len(inds)):
                global_transition_posterior_dirichlet_param[inds_C[i], inds[i]] = self.gamma_context
            
            if self.simple_sampling:
                coin_state["global_transition_probabilities"] = random_dirichlet_fast(global_transition_posterior_dirichlet_param)
            else:
                coin_state["global_transition_probabilities"] = random_dirichlet(global_transition_posterior_dirichlet_param)

        return coin_state
    
    def sample_global_cue_probabilities(self, coin_state: Dict[str, Any]):
        # global cue DP (eq. 9) for two channels: A and B
        max_a = int(np.max(self.cues[:, 0]))
        max_b = int(np.max(self.cues[:, 1]))

        if coin_state["trial"] == 0:
            coin_state["global_cue_probabilities_a"] = np.zeros((max_a + 1, self.particles))
            coin_state["global_cue_probabilities_a"][0, :] = 1.0

            coin_state["global_cue_probabilities_b"] = np.zeros((max_b + 1, self.particles))
            coin_state["global_cue_probabilities_b"][0, :] = 1.0
        else:
            # ---- channel A ----
            if not self.sample_crf_stirling:
                coin_state["m_cue_a"] = randnumtable_array(
                    np.tile(self.alpha_cue * coin_state["global_cue_probabilities_a"][None], (self.max_contexts + 1, 1, 1)),
                    coin_state["n_cue_a"],
                )
            else:
                coin_state["m_cue_a"], _, _, _ = sample_num_tables_CRF(
                    np.tile(self.alpha_cue * coin_state["global_cue_probabilities_a"][None], (self.max_contexts + 1, 1, 1)),
                    coin_state["n_cue_a"],
                )

            coin_state["global_cue_posterior_a"] = np.reshape(np.sum(coin_state["m_cue_a"], axis=0), (max_a + 1, self.particles))
            # allow novel cue at Q_a+1 (if within bounds)
            Qa1 = min(coin_state["Q_a"] + 1, max_a)
            coin_state["global_cue_posterior_a"][Qa1, np.arange(self.particles)] = self.gamma_cue

            if self.simple_sampling:
                coin_state["global_cue_probabilities_a"] = random_dirichlet_fast(coin_state["global_cue_posterior_a"])
            else:
                coin_state["global_cue_probabilities_a"] = random_dirichlet(coin_state["global_cue_posterior_a"])

            # ---- channel B ----
            if not self.sample_crf_stirling:
                coin_state["m_cue_b"] = randnumtable_array(
                    np.tile(self.alpha_cue * coin_state["global_cue_probabilities_b"][None], (self.max_contexts + 1, 1, 1)),
                    coin_state["n_cue_b"],
                )
            else:
                coin_state["m_cue_b"], _, _, _ = sample_num_tables_CRF(
                    np.tile(self.alpha_cue * coin_state["global_cue_probabilities_b"][None], (self.max_contexts + 1, 1, 1)),
                    coin_state["n_cue_b"],
                )

            coin_state["global_cue_posterior_b"] = np.reshape(np.sum(coin_state["m_cue_b"], axis=0), (max_b + 1, self.particles))
            Qb1 = min(coin_state["Q_b"] + 1, max_b)
            coin_state["global_cue_posterior_b"][Qb1, np.arange(self.particles)] = self.gamma_cue

            if self.simple_sampling:
                coin_state["global_cue_probabilities_b"] = random_dirichlet_fast(coin_state["global_cue_posterior_b"])
            else:
                coin_state["global_cue_probabilities_b"] = random_dirichlet(coin_state["global_cue_posterior_b"])

        return coin_state

    
    def update_local_transition_matrix(self, coin_state: Dict[str, Any]):
        # local context DP (eq. 8)
        coin_state["local_transition_matrix"] = (
            np.reshape(
                self.alpha_context * coin_state["global_transition_probabilities"],
                [1, self.max_contexts + 1, self.particles],
            )
            + coin_state["n_context"]
            + coin_state["kappa"] * np.eye(self.max_contexts + 1)[..., None]  # stickiness
        )

        coin_state["local_transition_matrix"] = coin_state["local_transition_matrix"] / np.sum(
            coin_state["local_transition_matrix"], axis=1, keepdims=True
        )

        # remove contexts with zero mass under the global transition distribution
        zero_mass_contexts = (
            np.reshape(coin_state["global_transition_probabilities"], (self.max_contexts + 1, 1, self.particles)) > 0
        )
        coin_state["local_transition_matrix"] = coin_state["local_transition_matrix"] * zero_mass_contexts

        # --- FIX: stationary_probabilities immer definieren, aber bei trial==0 nicht per solve berechnen ---
        if "stationary_probabilities" in self.store:
            coin_state["stationary_probabilities"] = np.zeros((self.max_contexts + 1, self.particles))

            # Trial 0: globale Transition ist initial (meist Beta[0]=1), Stationärverteilung als Default setzen
            if coin_state["trial"] == 0:
                coin_state["stationary_probabilities"][0, :] = 1.0
            else:
                for p in range(self.particles):
                    C = int(coin_state["C"][p])
                    transmat = coin_state["local_transition_matrix"][: (C + 1), : (C + 1), p]

                    # degenerierte Fälle abfangen
                    if transmat.ndim != 2 or transmat.shape[0] != transmat.shape[1] or transmat.shape[0] <= 1:
                        coin_state["stationary_probabilities"][0, p] = 1.0
                    else:
                        coin_state["stationary_probabilities"][: (C + 1), p] = stationary_distribution(transmat)

        return coin_state

    
    def update_local_cue_matrix(self, coin_state: Dict[str, Any]):
        max_a = int(np.max(self.cues[:, 0]))
        max_b = int(np.max(self.cues[:, 1]))

        # ---- A ----
        coin_state["local_cue_matrix_a"] = np.reshape(
            self.alpha_cue * coin_state["global_cue_probabilities_a"],
            (1, max_a + 1, self.particles)
        ) + coin_state["n_cue_a"]
        coin_state["local_cue_matrix_a"] = coin_state["local_cue_matrix_a"] / np.sum(
            coin_state["local_cue_matrix_a"], axis=1, keepdims=True
        )

        # ---- B ----
        coin_state["local_cue_matrix_b"] = np.reshape(
            self.alpha_cue * coin_state["global_cue_probabilities_b"],
            (1, max_b + 1, self.particles)
        ) + coin_state["n_cue_b"]
        coin_state["local_cue_matrix_b"] = coin_state["local_cue_matrix_b"] / np.sum(
            coin_state["local_cue_matrix_b"], axis=1, keepdims=True
        )

        # mask contexts with zero mass under global transition distribution
        zero_mass_contexts = (np.reshape(coin_state["global_transition_probabilities"], (self.max_contexts + 1, 1, self.particles)) > 0)
        coin_state["local_cue_matrix_a"] = coin_state["local_cue_matrix_a"] * zero_mass_contexts
        coin_state["local_cue_matrix_b"] = coin_state["local_cue_matrix_b"] * zero_mass_contexts

        return coin_state

    
    def sample_dynamics(self, coin_state: Dict[str, Any]):
        # sample state retention and drift parameters (eqs. S21 and S22)
        
        # prior mean and precision matrix (eq. 10)
        dynamics_mean = np.array([self.prior_mean_retention, 0])
        dynamics_lambda = np.eye(2) * np.array([self.prior_precision_retention, self.prior_precision_drift])
        
        # update the parameters of the posterior
        coin_state["dynamics_covariance"] = per_slice_invert(
            dynamics_lambda[..., None] + 
            np.transpose(np.reshape(
                coin_state["dynamics_ss_2"], 
                ((self.max_contexts+1)*self.particles, 2, 2)
            ), (1, 2, 0)) / (self.sigma_process_noise ** 2)
        )
        coin_state["dynamics_mean"] = per_slice_multiply(
            coin_state["dynamics_covariance"], 
            (np.dot(dynamics_lambda, dynamics_mean)[:, None] + 
            np.reshape(coin_state["dynamics_ss_1"], ((self.max_contexts+1) * self.particles, 2)).T / 
            (self.sigma_process_noise ** 2))[..., None]
        )
        
        # sample the parameters of the state dynamics function
        dynamics = random_truncated_bivariate_normal(
            coin_state["dynamics_mean"], 
            coin_state["dynamics_covariance"], 
        )
        coin_state["retention"] = np.reshape(dynamics[0, :], (self.max_contexts+1, self.particles))
        coin_state["drift"] = np.reshape(dynamics[1, :], (self.max_contexts+1, self.particles))
        
        coin_state["dynamics_mean"] = np.reshape(coin_state["dynamics_mean"], [2, self.max_contexts+1, self.particles])
        coin_state["dynamics_covariance"] = np.reshape(
            coin_state["dynamics_covariance"], (2, 2, self.max_contexts+1, self.particles)
        )
        
        return coin_state
    
    def sample_bias(self, coin_state: Dict[str, Any]):
        bias_mean = 0.0
        
        coin_state["bias_var"] = 1. / (self.prior_precision_bias + coin_state["bias_ss_2"] / (coin_state["sigma_observation_noise"] ** 2))
        coin_state["bias_mean"] = coin_state["bias_var"] * (
            self.prior_precision_bias * bias_mean + coin_state["bias_ss_1"] / (coin_state["sigma_observation_noise"] ** 2)
        )
        
        coin_state["bias"] = random_univariate_normal(coin_state["bias_mean"], coin_state["bias_var"])
        
        return coin_state
    
    def compute_marginal_distribution(self, coin_state: Dict[str, Any]):
        if "state_distribution" in self.store:
            # predict state (marginalisation over contexts and particles)
            x = np.reshape(self.state_values, (1, 1, self.state_values.size))
            mu = coin_state["state_mean"]
            std = np.sqrt(coin_state["state_var"])
            # TODO: check the dimensions!
            coin_state["state_distribution"] = np.sum(coin_state["predicted_probabilities"][..., None] * norm(mu[..., None], std[..., None]).pdf(x), axis=(0, 1)) / self.particles
        
        if "bias_distribution" in self.store:
            x = np.reshape(self.bias_values, (1, 1, self.bias_values.size))
            mu = coin_state["bias_mean"]
            std = np.sqrt(coin_state["bias_var"])
            coin_state["bias_distribution"] = np.sum(coin_state["predicted_probabilities"][..., None] * norm(mu[..., None], std[..., None]).pdf(x), axis=(0, 1)) / self.particles
            
        if "state_feedback_distribution" in self.store:
            x = np.reshape(self.state_feedback_values, (1, 1, self.state_feedback_values.size))
            mu = coin_state["state_feedback_mean"]
            std = np.sqrt(coin_state["state_feedback_var"])
            coin_state["state_feedback_distribution"] = np.sum(coin_state["predicted_probabilities"][..., None] * norm(mu[..., None], std[..., None]).pdf(x), axis=(0, 1)) / self.particles
            
        return coin_state
    
    def store_function(self, coin_state: Dict[str, Any], variable: str):
        if variable in ["Kalman_gain_given_cstar2", "state_given_cstar2"]:
            store_on = "previous_trial"
        else:
            store_on = "current_trial"
            
        if "stored" not in coin_state:
            coin_state["stored"] = {}
        
        if ((coin_state["trial"] == 0) and (store_on == "current_trial")) or ((coin_state["trial"] == 1) and (store_on == "previous_trial")):
            s = list(coin_state[variable].shape) + [coin_state["num_trials"]]
            coin_state["stored"][variable] = np.ones(s) * np.nan
            
        if store_on == "current_trial":
            trial = coin_state["trial"]
        elif store_on == "previous_trial":
            trial = coin_state["trial"] - 1
        
        coin_state["stored"][variable][..., trial] = coin_state[variable]
        
        return coin_state

    def update_sufficient_statistics_global_transition_probabilities(self, coin_state: Dict[str, Any]):
        inds_1 = coin_state["previous_context"] - 1
        inds_2 = coin_state["context"] -1 # TODO: is the -1 right?
        inds_3 = np.arange(self.particles)
        
        coin_state["n_context"][inds_1, inds_2, inds_3] += 1

        return coin_state
    
    def update_sufficient_statistics_global_cue_probabilities(self, coin_state: Dict[str, Any]):
        inds_ctx = coin_state["context"] - 1
        inds_p = np.arange(self.particles)

        qa = int(self.cues[coin_state["trial"], 0])
        qb = int(self.cues[coin_state["trial"], 1])

        inds_a = np.full((self.particles,), qa, dtype=int)
        inds_b = np.full((self.particles,), qb, dtype=int)

        coin_state["n_cue_a"][inds_ctx, inds_a, inds_p] += 1
        coin_state["n_cue_b"][inds_ctx, inds_b, inds_p] += 1

        return coin_state

    
    def update_sufficient_statistics_dynamics(self, coin_state: Dict[str, Any]):
        # eq. (S20)
        # augment the state vector: x_{t-1} -> [x_{t-1}, 1]
        x_a = np.ones((self.max_contexts+1, self.particles, 2))
        x_a[:, :, 0] = coin_state["previous_x_dynamics"]
        
        # identify states that are not novel
        I = np.reshape(np.sum(coin_state["n_context"], axis=1), (self.max_contexts+1, self.particles)) > 0
        
        SS = coin_state["x_dynamics"][..., None] * x_a # x_t * [x_{t-1}, 1]
        coin_state["dynamics_ss_1"] = coin_state["dynamics_ss_1"] + SS * I[..., None]
        
        SS = x_a[..., None] * x_a[:, :, None, :]
        coin_state["dynamics_ss_2"] = coin_state['dynamics_ss_2'] + SS * I[..., None, None]
        
        return coin_state
    
    def update_sufficient_statistics_bias(self, coin_state: Dict[str, Any]):
        coin_state["bias_ss_1"][coin_state["inds_observed"][0], coin_state["inds_observed"][1]] += coin_state["state_feedback"] - coin_state["x_bias"]
        coin_state["bias_ss_2"][coin_state["inds_observed"][0], coin_state["inds_observed"][1]] += 1
        
        return coin_state
    
    def set_store_property_for_plots(self):
        temp = []
        if self.plot_state_given_context:
            temp.extend(["state_mean", "state_var"])
        if self.plot_predicted_probabilities:
            temp.append("predicted_probabilities")
        if self.plot_responsibilities:
            temp.append("responsibilities")
        if self.plot_stationary_probabilities:
            temp.append("stationary_probabilities")
        if self.plot_retention_given_context:
            temp.extend(["dynamics_mean", "dynamics_covariance"])
        if self.plot_drift_given_context:
            temp.extend(["dynamics_mean", "dynamics_covariance"])
        if self.plot_bias_given_context:
            if self.infer_bias:
                temp.extend(["bias_mean", "bias_var"])
            else:
                raise ValueError("You must set the flag 'infer_bias' to True in order to plot bias given context.")
        if self.plot_global_transition_probabilities:
            temp.append("global_transition_probabilities")
        if self.plot_local_transition_probabilities:
            temp.append("local_transition_matrix")
        if self.plot_global_cue_probabilities:
            temp.extend(["global_cue_probabilities_a", "global_cue_probabilities_b"])
        if self.plot_local_cue_probabilities:
            temp.extend(["local_cue_matrix_a", "local_cue_matrix_b"])  
        if self.plot_state:
            temp.extend(["state_distribution", "average_state"])
        if self.plot_average_state:
            temp.append("average_state")
        if self.plot_bias:
            if self.infer_bias:
                temp.extend(["bias_distribution", "implicit"])
            else:
                raise ValueError("You must set the flag 'infer_bias' to True in order to plot bias.")
        if self.plot_average_bias:
            temp.append("implicit")
        if self.plot_state_feedback:
            temp.append("state_feedback_distribution")
        if self.plot_explicit_component:
            temp.append("explicit")
        if self.plot_implicit_component:
            temp.append("implicit")
        if self.plot_Kalman_gain_given_cstar1:
            temp.append("Kalman_gain_given_cstar1")
        if self.plot_predicted_probability_cstar1:
            temp.append("predicted_probability_cstar1")
        if self.plot_state_given_cstar1:
            temp.append("state_given_cstar1")
        if self.plot_Kalman_gain_given_cstar2:
            temp.append("Kalman_gain_given_cstar2")
        if self.plot_state_given_cstar2:
            temp.append("state_given_cstar2")
        if self.plot_predicted_probability_cstar3:
            temp.append("predicted_probability_cstar3")
        if self.plot_state_given_cstar3:
            temp.append("state_given_cstar3")
        
        if len(temp) > 0:
            temp.extend(["context", "inds_resampled"])
        
        for v in temp:
            if v not in self.store:
                self.store.append(v)

    def plot_coin(self, S: Dict[str, Any]):
        variables_requiring_context_relabelling = [
            "state_given_context", 
            "predicted_probabilities", 
            "responsibilities", 
            "stationary_probabilities", 
            "retention_given_context", 
            "drift_given_context", 
            "bias_given_context", 
            "global_transition_probabilities", 
            "local_transition_probabilities", 
            "global_cue_probabilities", 
            "local_cue_probabilities", 
        ]
        
        for i in range(len(variables_requiring_context_relabelling)):
            s = variables_requiring_context_relabelling[i]
            if self.__dict__[f"plot_{s}"]:
                P, S, optim_assignment, from_unique, c_seq, C = self.find_optimal_context_labels(S)
                P, _ = self.compute_variables_for_plotting(P, S, optim_assignment, from_unique, c_seq, C)
                break
            elif i == (len(variables_requiring_context_relabelling)-1):
                P = self.preallocate_memory([]) # TODO: how does it handle empty dictionary?
                P = self.integrate_over_runs(P, S)
        
        self.generate_figures(P)
        return P

    def find_optimal_context_labels(self, S: Dict[str, Any]):
        inds_resampled = self.resample_inds(S)
        context_sequence = self.context_sequence(S, inds_resampled)
        C, _, _, mode_number_of_contexts = self.posterior_number_of_contexts(context_sequence, S)
        
        P = {}
        P["mode_number_of_contexts"] = mode_number_of_contexts
        
        # context label permutations
        # flipping 
        L = np.array(list(permutations(np.arange(1, np.max(mode_number_of_contexts)+1)))[::-1])
        L = np.transpose(L[None], (2, 0, 1)) # (C, 1, C!)
        n_perms = factorial(int(np.max(mode_number_of_contexts))) # + 1) # TODO: do we need +1?
        
        num_trials = len(self.perturbations)
        
        f = {}
        to_unique = {}
        from_unique = {}
        optimal_assignment = {}
        
        with trange(num_trials, desc="Finding optimal context labels") as pbar:
            for i in pbar:
        # for i in range(num_trials):
        #     if np.mod(i+1, 50) == 0:
        #         print(f"Finding optimal context labels (trial = {i+1})")
            
                # exclude sequences for which C > max(mode_number_of_context) as these sequences
                # (and their descendents) will never be analysed
                f[i] = np.where(C[:, i] <= np.max(P["mode_number_of_contexts"]))[0]
                
                # identify unique sequences (to avoid performing the same computations multiple times)
                unique_seqs, inds, reverse_inds = np.unique(
                    context_sequence[i][f[i]], axis=0, return_index=True, return_inverse=True
                )
                to_unique[i] = inds
                from_unique[i] = reverse_inds
                
                n_sequences = len(unique_seqs)
                
                # identify particles that have the same number of contexts as the most common number of
                # contexts (only these particles will be analysed)
                valid_particle_inds = (C[f[i], i] == P["mode_number_of_contexts"][i])
                
                if i == 0:
                    # hamming distances on trial 0
                    # dimension 2 of H considers all possible label permutations
                    H = (L[[0], :, :] != 1) * 1.0 # (1, 1, num_permutations)
                else:
                    # identify a valid parent of each unique sequence
                    # i.e., a sequence on the previous trial that is identical up to the previous trial
                    inds, _ = np.where(f[i-1][:, None] == inds_resampled[f[i][to_unique[i]], i][None])
                    parent = from_unique[i-1][inds]
                    
                    # pass Hamming distances from parents to children
                    inds_1 = np.tile(parent[:, None, None], [1, n_sequences, n_perms])
                    inds_2 = np.tile(parent[None, :, None], [n_sequences, 1, n_perms])
                    inds_3 = np.tile(np.arange(n_perms)[None, None], [n_sequences, n_sequences, 1])
                    
                    H_new = H[inds_1, inds_2, inds_3]

                    H = H_new.copy()
                    
                    # recursively update Hamming distances
                    # dimension 2 of H considers all possible label permutations
                    for seq in range(n_sequences):
                        H[seq:, [seq], :] = H[seq:, [seq], :] + (unique_seqs[seq, -1] != L[unique_seqs[seq:, -1]-1, :, :]) * 1.0
                        H[seq, seq:, :] = H[seq:, seq, :] # by symmetry of Hamming distance\
            
                # compute the Hamming distance between each pair of sequences (after optimally permuting labels)
                H_optimal = np.min(H, axis=2)
                
                # count the number of times each unique sequence occurs
                sequence_count = np.sum(
                    from_unique[i][valid_particle_inds][:, None] == np.arange(len(unique_seqs))[None], 
                    axis=0, 
                )
                
                # compute the mean optimal Hamming distance of each sequence to all other sequences.
                # the distance from sequence i to sequence j is weighted by the number of times sequence j occurs.
                # if i == j, this weight is reduced by 1 so that the distance from one instance of sequence i to itself is ignore.
                H_mean = np.mean(H_optimal * (sequence_count[None] - np.eye(n_sequences)), axis=1)
                
                # assign infinite distance to invalid sequences 
                # i.e., sequences for which the number of contexts is not equal to the most common number of contexts
                H_mean[sequence_count == 0] = np.inf
                
                # find the index of the typical sequence 
                # (the sequence with minimum mean optimal Hamming distance to all other sequences)
                min_ind = np.argmin(H_mean, axis=0)
                
                # typical context sequence
                typical_sequence = unique_seqs[min_ind, :]
                
                # store the optimal permutation of labels for each sequence with respect to the typical sequence
                j = np.argmin(H[min_ind, :, :], axis=-1)
                optimal_assignment[i] = np.transpose(
                    L[:int(mode_number_of_contexts[i]), :, j].reshape((int(mode_number_of_contexts[i]), -1, 1)), 
                    [2, 1, 0], 
                )[0]
        
        return P, S, optimal_assignment, from_unique, context_sequence, C
        
    def resample_inds(self, S: Dict[str, Any]):
        num_trials = len(self.perturbations)
        
        inds_resampled = np.zeros((self.particles * self.runs, num_trials), dtype=int)
        
        for n in range(self.runs):
            p = self.particles * n + np.arange(self.particles)
            inds_resampled[p, :] = self.particles * n + S["runs"][n]["inds_resampled"]
        
        return inds_resampled
    
    def context_sequence(self, S: Dict[str, Any], inds_resampled: np.ndarray):
        num_trials = len(self.perturbations)
        
        context_seq = {
            i: np.zeros((self.particles * self.runs, i+1), dtype=int) 
            for i in range(num_trials)
        }
        
        for n in range(self.runs):
            p = self.particles * n + np.arange(self.particles)
            for i in range(num_trials):
                if i > 0:
                    context_seq[i][p, :i] = context_seq[i-1][p, :]
                    context_seq[i][p, :] = context_seq[i][inds_resampled[p, i], :]
                context_seq[i][p, i] = S["runs"][n]["context"][:, i]
                
        return context_seq
    
    def posterior_number_of_contexts(self, context_sequence: Dict[int, Any], S: Dict[str, Any]):
        num_trials = len(self.perturbations)
        
        # number of contexts per particle per run
        C = np.zeros((self.particles * self.runs, num_trials), dtype=int)
        for n in range(self.runs):
            p = self.particles * n + np.arange(self.particles)
            for i in range(num_trials):
                C[p, i] = np.max(context_sequence[i][p, :], axis=1)
        
        particle_weight = np.repeat(S["weights"], self.particles) / self.particles
        
        posterior = np.zeros((self.max_contexts+1, num_trials))
        posterior_mean = np.zeros((num_trials, ))
        posterior_mode = np.zeros((num_trials, ))
        
        for i in range(num_trials):
            for context in range(np.max(C[:, i])):
                posterior[context, i] = np.sum((C[:, i] == (context+1)) * particle_weight)
            
            posterior_mean[i] = np.sum((np.arange(self.max_contexts+1) + 1) * posterior[:, i])
            posterior_mode[i] = np.argmax(posterior[:, i]) + 1
        
        return C, posterior, posterior_mean, posterior_mode

    def compute_variables_for_plotting(
        self, 
        P: Dict[str, Any], 
        S: Dict[str, Any], 
        optimal_assignment: Dict[int, Any], 
        from_unique: Dict[int, Any], 
        context_sequence: Dict[int, Any], 
        C: np.ndarray, 
    ):
        num_trials = len(self.perturbations)
        
        P = self.preallocate_memory(P)
        
        n_particles_used = np.zeros((num_trials, self.runs))
        for i in range(num_trials):
            if np.mod(i+1, 50) == 0:
                print(f"Permuting context labels (trial = {i+1})")
            
            # cumulative number of particles for which C <= np.max(P["mode_number_of_contexts"])
            N = 0
            
            for n in range(self.runs):
                # inds of particles of the current run
                p = self.particles * n + np.arange(self.particles)

                # inds of particles that are either valid now or could be valid in the future
                # C <= np.max(P["mode_number_of_contexts"])
                valid_future = np.where(C[p, i] <= np.max(P["mode_number_of_contexts"]))[0]
                
                # inds of particles that are valid now
                # C == np.max(P["mode_number_of_contexts"])
                valid_now = np.where(C[p, i] == P["mode_number_of_contexts"][i])[0]
                n_particles_used[i, n] = len(valid_now)
                
                if len(valid_now) > 0:
                    for particle in valid_now:
                        # index of the optimal label permutations of the current particle
                        ind = N + np.where(particle == valid_future)[0]
                        
                        # is the latest context a novel context
                        # this is needed to store novel context probabilities
                        context_trajectory = context_sequence[i][p[particle], :]
                        try:
                            novel_context = context_trajectory[i] > np.max(context_trajectory[:i])
                        except Exception as e:
                            novel_context = False
                        
                        S = self.relabel_context_variables(S, optimal_assignment[i][from_unique[i][ind], :].astype(int)-1, novel_context, particle, i, n)
                    P = self.integrate_over_particles(S, P, valid_now, i, n)
                
                N += len(valid_future)
        
        P = self.integrate_over_runs(P, S)
        P = self.normalise_relabelled_variables(P, n_particles_used, S)
        
        if self.plot_state_given_context:
            # keep the novel-context slice as its own (state_values x trials x 1)
            P["state_given_novel_context"] = P["state_given_context"][:, :, -1][..., None]
            # keep only the known contexts on the left
            P["state_given_context"] = P["state_given_context"][:, :, :-1]
   
        return P, S
        
   
    def preallocate_memory(self, P: Dict[str, Any]):
        num_trials = len(self.perturbations)
        mode_number_of_contexts = P["mode_number_of_contexts"].astype(int)

        if self.plot_state_given_context:
            P["state_given_context"] = np.full(
                (self.state_values.size, num_trials, np.max(mode_number_of_contexts)+1, self.runs), np.nan
            )
        if self.plot_predicted_probabilities:
            P["predicted_probabilities"] = np.full((num_trials, np.max(mode_number_of_contexts)+1, self.runs), np.nan)
            P["predicted_probabilities"][0, -1, :] = 1
        if self.plot_responsibilities:
            P["responsibilities"] = np.full((num_trials, np.max(mode_number_of_contexts)+1, self.runs), np.nan)
        if self.plot_stationary_probabilities:
            P["stationary_probabilities"] = np.full((num_trials, np.max(mode_number_of_contexts)+1, self.runs), np.nan)
        if self.plot_retention_given_context:
            P["retention_given_context"] = np.zeros(
                (self.retention_values.size, num_trials, np.max(mode_number_of_contexts), self.runs)
            )
        if self.plot_drift_given_context:
            P["drift_given_context"] = np.zeros(
                (self.drift_values.size, num_trials, np.max(mode_number_of_contexts), self.runs)
            )
        if self.plot_bias_given_context:
            P["bias_given_context"] = np.zeros(
                (self.bias_values.size, num_trials, np.max(mode_number_of_contexts), self.runs)
            )
        if self.plot_global_transition_probabilities:
            P["global_transition_probabilities"] = np.full((num_trials, np.max(mode_number_of_contexts)+1, self.runs), np.nan)
        if self.plot_local_transition_probabilities:
            P["local_transition_probabilities"] = np.full(
                (np.max(mode_number_of_contexts), np.max(mode_number_of_contexts)+1, num_trials, self.runs), np.nan
            )

        # ---- UPDATED for 2D cues ----
        if (self.cues is not None) and (len(self.cues) > 0):
            cues = np.asarray(self.cues)
            max_a = int(np.max(cues[:, 0]))
            max_b = int(np.max(cues[:, 1]))

            if self.plot_global_cue_probabilities:
                P["global_cue_probabilities_a"] = np.full((num_trials, max_a + 1, self.runs), np.nan)
                P["global_cue_probabilities_b"] = np.full((num_trials, max_b + 1, self.runs), np.nan)

            if self.plot_local_cue_probabilities:
                Cmax = int(np.max(mode_number_of_contexts))
                P["local_cue_probabilities_a"] = np.full((Cmax, max_a + 1, num_trials, self.runs), np.nan)
                P["local_cue_probabilities_b"] = np.full((Cmax, max_b + 1, num_trials, self.runs), np.nan)

        if self.plot_state:
            P["state"] = np.full((self.state_values.size, num_trials, self.runs), np.nan)
        if self.plot_average_state or self.plot_state:
            P["average_state"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_bias:
            P["bias"] = np.full((self.bias_values.size, num_trials, self.runs), np.nan)
        if self.plot_average_bias or self.plot_bias:
            P["average_bias"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_state_feedback:
            P["state_feedback"] = np.full((self.state_feedback_values.size, num_trials, self.runs), np.nan)
        if self.plot_explicit_component:
            P["explicit_component"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_implicit_component:
            P["implicit_component"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_Kalman_gain_given_cstar1:
            P["Kalman_gain_given_cstar1"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_predicted_probability_cstar1:
            P["predicted_probability_cstar1"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_state_given_cstar1:
            P["state_given_cstar1"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_Kalman_gain_given_cstar2:
            P["Kalman_gain_given_cstar2"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_state_given_cstar2:
            P["state_given_cstar2"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_predicted_probability_cstar3:
            P["predicted_probability_cstar3"] = np.full((num_trials, self.runs), np.nan)
        if self.plot_state_given_cstar3:
            P["state_given_cstar3"] = np.full((num_trials, self.runs), np.nan)

        P["average_state_feedback"] = np.full((num_trials, self.runs), np.nan)
        return P

    def relabel_context_variables(
        self,
        S: Dict[str, Any],
        optimal_assignment: np.ndarray,
        novel_context: bool,
        particle: int,
        trial: int,
        run: int,
    ):
        optimal_assignment = np.asarray(optimal_assignment).astype(int).reshape(-1)
        C = optimal_assignment.size
        num_trials = len(self.perturbations)

        if trial < (num_trials - 1):
            if self.plot_state_given_context:
                S["runs"][run]["state_mean"][optimal_assignment, particle, trial+1] = S["runs"][run]["state_mean"][:C, particle, trial+1]
                S["runs"][run]["state_var"][optimal_assignment, particle, trial+1]  = S["runs"][run]["state_var"][:C, particle, trial+1]
            if self.plot_predicted_probabilities:
                S["runs"][run]["predicted_probabilities"][optimal_assignment, particle, trial+1] = S["runs"][run]["predicted_probabilities"][:C, particle, trial+1]

        if self.plot_responsibilities:
            if (trial == 0) or novel_context:
                S["runs"][run]["responsibilities"][np.concatenate([np.arange(C-1), np.array([C])]), particle, trial] = \
                    S["runs"][run]["responsibilities"][optimal_assignment, particle, trial]
                S["runs"][run]["responsibilities"][C-1, particle, trial] = np.nan
            else:
                S["runs"][run]["responsibilities"][np.arange(C+1), particle, trial] = \
                    S["runs"][run]["responsibilities"][np.concatenate([optimal_assignment, np.array([C])]), particle, trial]

        if self.plot_stationary_probabilities:
            S["runs"][run]["stationary_probabilities"][optimal_assignment, particle, trial] = \
                S["runs"][run]["stationary_probabilities"][:C, particle, trial]

        # FIX: dynamics_covariance statt dynamics_var
        if self.plot_retention_given_context or self.plot_drift_given_context:
            S["runs"][run]["dynamics_mean"][:, optimal_assignment, particle, trial] = S["runs"][run]["dynamics_mean"][:, :C, particle, trial]
            S["runs"][run]["dynamics_covariance"][:, :, optimal_assignment, particle, trial] = S["runs"][run]["dynamics_covariance"][:, :, :C, particle, trial]

        if self.plot_bias_given_context:
            S["runs"][run]["bias_mean"][optimal_assignment, particle, trial] = S["runs"][run]["bias_mean"][:C, particle, trial]
            S["runs"][run]["bias_var"][optimal_assignment, particle, trial]  = S["runs"][run]["bias_var"][:C, particle, trial]

        # FIX: global_transition_probabilities statt global_transition_posterior
        if self.plot_global_transition_probabilities:
            # beta hat Länge C+1 (inkl novel bei index C)
            beta = S["runs"][run]["global_transition_probabilities"][:(C+1), particle, trial]
            S["runs"][run]["global_transition_probabilities"][np.concatenate([optimal_assignment, np.array([C])]), particle, trial] = beta

        if self.plot_local_transition_probabilities:
            S["runs"][run]["local_transition_matrix"][:C, :(C+1), particle, trial] = \
                self.permute_transition_matrix_columns_and_rows(
                    S["runs"][run]["local_transition_matrix"][:C, :(C+1), particle, trial],
                    optimal_assignment
                )

        if self.plot_local_cue_probabilities:
            S["runs"][run]["local_cue_matrix_a"][optimal_assignment, :, particle, trial] = S["runs"][run]["local_cue_matrix_a"][:C, :, particle, trial]
            S["runs"][run]["local_cue_matrix_b"][optimal_assignment, :, particle, trial] = S["runs"][run]["local_cue_matrix_b"][:C, :, particle, trial]

        return S

    def permute_transition_matrix_columns_and_rows(self, transmat: np.ndarray, optimal_assignment: np.ndarray):
        """
        transmat shape: (C, C+1)  rows = from-contexts (known only)
                        cols = to-contexts (known C) + novel column at index C
        optimal_assignment: permutation of [0..C-1] (length C)
        """
        optimal_assignment = np.asarray(optimal_assignment).astype(int).reshape(-1)
        C = optimal_assignment.size

        # permute rows (from)
        row_perm = optimal_assignment

        # permute columns (to) for known contexts, keep last column = novel
        col_perm = np.concatenate([optimal_assignment, np.array([C])])

        return transmat[np.ix_(row_perm, col_perm)]
        

    def integrate_over_particles(self, S, P, particles, trial, run):
        C = int(P["mode_number_of_contexts"][trial])
        novel_context = int(np.max(P["mode_number_of_contexts"])) + 1
        num_trials = len(self.perturbations)

        if trial < (num_trials - 1):
            if self.plot_state_given_context:
                mu = np.transpose(S["runs"][run]["state_mean"][:(C+1), particles, trial+1][..., None], [2, 1, 0])
                sd = np.transpose(np.sqrt(S["runs"][run]["state_var"][:(C+1), particles, trial+1][..., None]), [2, 1, 0])
                P["state_given_context"][:, trial+1, np.concatenate([np.arange(C), np.array([novel_context])-1]), run] = \
                    np.sum(norm(mu, sd).pdf(self.state_values[:, None, None]), axis=1)

            if self.plot_predicted_probabilities:
                P["predicted_probabilities"][trial+1, np.concatenate([np.arange(C), np.array([novel_context])-1]), run] = \
                    np.sum(S["runs"][run]["predicted_probabilities"][:(C+1), particles, trial+1], axis=1)

        if self.plot_responsibilities:
            P["responsibilities"][trial, np.concatenate([np.arange(C), np.array([novel_context])-1]), run] = \
                self.sum_along_dimension(S["runs"][run]["responsibilities"][:(C+1), particles, trial], axis=1)

        if self.plot_stationary_probabilities:
            P["stationary_probabilities"][trial, np.concatenate([np.arange(C), np.array([novel_context])-1]), run] = \
                np.sum(S["runs"][run]["stationary_probabilities"][:(C+1), particles, trial], axis=1)

        if self.plot_global_transition_probabilities:
            beta = S["runs"][run]["global_transition_probabilities"][:(C+1), particles, trial]  # (C+1, n_particles)
            P["global_transition_probabilities"][trial, np.concatenate([np.arange(C), np.array([novel_idx])]), run] = \
                np.sum(beta, axis=1)
        
        if self.plot_local_transition_probabilities:
            P["local_transition_probabilities"][:C, np.concatenate([np.arange(C), np.array([novel_context])]), trial, run] = \
                np.sum(S["runs"][run]["local_transition_matrix"][:C, :(C+1), particles, trial], axis=2)

        # ---- UPDATED for 2D cues ----
        if self.plot_local_cue_probabilities:
            # P["local_cue_probabilities_*"] is (Cmax, max_q+1, trials, runs)
            P["local_cue_probabilities_a"][:C, :, trial, run] = np.sum(
                S["runs"][run]["local_cue_matrix_a"][:C, :, particles, trial], axis=2
            )
            P["local_cue_probabilities_b"][:C, :, trial, run] = np.sum(
                S["runs"][run]["local_cue_matrix_b"][:C, :, particles, trial], axis=2
            )

        return P

    def integrate_over_runs(self, P: Dict[str, Any], S: Dict[str, Any]):
        if self.plot_state_given_context:
            P["state_given_context"] = self.weighted_sum_along_dimension(P["state_given_context"], S, dim=3)
        if self.plot_predicted_probabilities:
            P["predicted_probabilities"] = self.weighted_sum_along_dimension(P["predicted_probabilities"], S, dim=2)
        if self.plot_responsibilities:
            P["responsibilities"] = self.weighted_sum_along_dimension(P["responsibilities"], S, dim=2)
        if self.plot_stationary_probabilities:
            P["stationary_probabilities"] = self.weighted_sum_along_dimension(P["stationary_probabilities"], S, dim=2)
        if self.plot_retention_given_context:
            P["retention_given_context"] = self.weighted_sum_along_dimension(P["retention_given_context"], S, dim=3)
        if self.plot_drift_given_context:
            P["drift_given_context"] = self.weighted_sum_along_dimension(P["drift_given_context"], S, dim=3)
        if self.plot_bias_given_context:
            P["bias_given_context"] = self.weighted_sum_along_dimension(P["bias_given_context"], S, dim=3)
        if self.plot_global_transition_probabilities:
            P["global_transition_probabilities"] = self.weighted_sum_along_dimension(P["global_transition_probabilities"], S, dim=2)
        if self.plot_local_transition_probabilities:
            P["local_transition_probabilities"] = self.weighted_sum_along_dimension(P["local_transition_probabilities"], S, dim=3)

        # ---- UPDATED for 2D cues ----
        if self.plot_global_cue_probabilities:
            num_trials = len(self.perturbations)

            for n in range(self.runs):
                # stored shape: (max_q+1, particles, trials)
                beta_a = S["runs"][n]["global_cue_probabilities_a"]
                beta_b = S["runs"][n]["global_cue_probabilities_b"]

                for t in range(num_trials):
                    P["global_cue_probabilities_a"][t, :, n] = np.sum(beta_a[:, :, t], axis=1)  # sum over particles
                    P["global_cue_probabilities_b"][t, :, n] = np.sum(beta_b[:, :, t], axis=1)

            P["global_cue_probabilities_a"] = self.weighted_sum_along_dimension(P["global_cue_probabilities_a"], S, dim=2)
            P["global_cue_probabilities_b"] = self.weighted_sum_along_dimension(P["global_cue_probabilities_b"], S, dim=2)

        if self.plot_local_cue_probabilities:
            P["local_cue_probabilities_a"] = self.weighted_sum_along_dimension(P["local_cue_probabilities_a"], S, dim=3)
            P["local_cue_probabilities_b"] = self.weighted_sum_along_dimension(P["local_cue_probabilities_b"], S, dim=3)

        # --- Rest unverändert ---
        if self.plot_state:
            for n in range(self.runs):
                P["state"][:, :, n] = S["runs"][n]["state_distribution"]
            P["state"] = self.weighted_sum_along_dimension(P["state"], S, dim=2)

        if self.plot_average_state or self.plot_state:
            for n in range(self.runs):
                P["average_state"][:, n] = S["runs"][n]["average_state"]
            P["average_state"] = self.weighted_sum_along_dimension(P["average_state"], S, dim=1)

        if self.plot_bias:
            for n in range(self.runs):
                P["bias"][:, :, n] = S["runs"][n]["bias_distribution"]
            P["bias"] = self.weighted_sum_along_dimension(P["bias"], S, dim=2)

        if self.plot_average_bias or self.plot_bias:
            for n in range(self.runs):
                P["average_bias"][:, n] = S["runs"][n]["implicit"]
            P["average_bias"] = self.weighted_sum_along_dimension(P["average_bias"], S, dim=1)

        if self.plot_state_feedback:
            for n in range(self.runs):
                P["state_feedback"][:, :, n] = S["runs"][n]["state_feedback_distribution"]
            P["state_feedback"] = self.weighted_sum_along_dimension(P["state_feedback"], S, dim=2)

        if self.plot_explicit_component:
            for n in range(self.runs):
                P["explicit_component"][:, n] = S["runs"][n]["explicit"]
            P["explicit_component"] = self.weighted_sum_along_dimension(P["explicit_component"], S, dim=1)

        if self.plot_implicit_component:
            for n in range(self.runs):
                P["implicit_component"][:, n] = S["runs"][n]["implicit"]
            P["implicit_component"] = self.weighted_sum_along_dimension(P["implicit_component"], S, dim=1)

        for n in range(self.runs):
            P["average_state_feedback"][:, n] = S["runs"][n]["motor_output"]
        P["average_state_feedback"] = self.weighted_sum_along_dimension(P["average_state_feedback"], S, dim=1)

        return P
   
    def weighted_sum_along_dimension(self, X: np.ndarray, S: Dict[str, Any], dim: int = None, axis: int = None):
        if dim is None:
            dim = axis
        nan_inds = np.all(np.isnan(X), axis=dim)
        shape = [1] * X.ndim
        shape[dim] = S["weights"].size
        X = np.nansum(X * np.reshape(S["weights"], shape), axis=dim)
        X[nan_inds] = np.nan
        return X
    
    def sum_along_dimension(self, X: np.ndarray, dim: int = None, axis: int = None):
        #hinzugefügte funktion
        if dim is None:
            dim = axis
        if dim is None:
            raise ValueError("sum_along_dimension: provide dim or axis")
        nan_inds = np.all(np.isnan(X), axis=dim)
        out = np.nansum(X, axis=dim)
        out[nan_inds] = np.nan
        return out

    def normalise_relabelled_variables(self, P, n_particles_used, S):
        Z = np.sum(n_particles_used * S["weights"], axis=1, keepdims=True)

        if self.plot_state_given_context:
            P["state_given_context"][:, 1:, :] = P["state_given_context"][:, 1:, :] / Z[:-1][None]
        if self.plot_predicted_probabilities:
            P["predicted_probabilities"][1:, :] = P["predicted_probabilities"][1:, :] / Z[:-1]
        if self.plot_responsibilities:
            P["responsibilities"] = P["responsibilities"] / Z[None]
            P["novel_context_responsibility"] = P["responsibilities"][:, -1]
            P["known_context_responsibilities"] = P["responsibilities"][:, :-1]
        if self.plot_stationary_probabilities:
            P["stationary_probabilities"] = P["stationary_probabilities"] / Z[None]
        if self.plot_retention_given_context:
            P["retention_given_context"] = P["retention_given_context"] / Z[:, None]
        if self.plot_drift_given_context:
            P["drift_given_context"] = P["drift_given_context"] / Z[:, None]
        if self.plot_bias_given_context:
            P["bias_given_context"] = P["bias_given_context"] / Z[:, None]
        if self.plot_global_transition_probabilities:
            P["global_transition_probabilities"] = P["global_transition_probabilities"] / Z[None]
        if self.plot_local_transition_probabilities:
            P["local_transition_probabilities"] = P["local_transition_probabilities"] / Z[None, None]

        # ---- UPDATED for 2D cues ----
        if self.plot_global_cue_probabilities:
            P["global_cue_probabilities_a"] = P["global_cue_probabilities_a"] / self.particles
            P["global_cue_probabilities_b"] = P["global_cue_probabilities_b"] / self.particles
        if self.plot_local_cue_probabilities:
            # Z: (T, 1) -> wir brauchen (1, 1, T)
            Z3 = Z[:, 0][None, None, :]   # (1, 1, T)

            P["local_cue_probabilities_a"] = P["local_cue_probabilities_a"] / Z3
            P["local_cue_probabilities_b"] = P["local_cue_probabilities_b"] / Z3


        return P

    def generate_figures(self, P: Dict[str, Any]):
        colors = self.colors()

        lw = 2
        font_size = 15

        num_trials = len(self.perturbations)
        os.makedirs(self.fig_dir, exist_ok=True)

        if self.plot_state_given_context:
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            y_lims = [self.state_values[0], self.state_values[-1]]
            y_ticks = [-1.0, 0.0, 1.0]
            self.plot_image(
                P["state_given_context"],
                y_lims,
                y_ticks,
                colors["contexts"][: np.max(P["mode_number_of_contexts"]).astype(int), :],
                ax=ax[0],
            )
            ax[0].set_xticks([0, num_trials - 1])
            ax[0].set_xticklabels([1, num_trials])
            ax[0].set_xlim([0, num_trials - 1])

            ax[0].set_ylabel("state|context")
            ax[0].set_xlabel("trials")

            self.plot_image(P["state_given_novel_context"], y_lims, y_ticks, colors["new_context"], ax=ax[1])
            ax[1].set_xticks([0, num_trials - 1])
            ax[1].set_xticklabels([1, num_trials])
            ax[1].set_xlim([0, num_trials - 1])

            ax[1].set_ylabel("state|novel_context")
            ax[1].set_xlabel("trials")

            fig.savefig(os.path.join(self.fig_dir, "state_given_contexts.png"))

            # ---- Option B: add a line showing the peak of novel-context distribution ----
            novel = P["state_given_novel_context"][:, :, 0]  # (state_values, trials)

            # normalise per trial
            den = np.nansum(novel, axis=0)  # (trials,)
            valid = np.isfinite(den) & (den > 0)

            peak_state = np.full(novel.shape[1], np.nan)

            novel_norm = np.full_like(novel, np.nan)
            novel_norm[:, valid] = novel[:, valid] / den[valid][None, :]

            if np.any(valid):
                peak_idx = np.nanargmax(novel_norm[:, valid], axis=0)  # only valid trials
                peak_state[valid] = self.state_values[peak_idx]

            # convert state value -> pixel y coordinate so it overlays on the heatmap
            n_pixels = len(self.state_values)
            y_lims = [self.state_values[0], self.state_values[-1]]
            peak_y = self.map_to_pixel_space(n_pixels, y_lims, peak_state)

            ax[1].plot(np.arange(novel.shape[1]), peak_y, linewidth=2)

            fig.savefig(os.path.join(self.fig_dir, "state_given_contexts.png"))

        if self.plot_predicted_probabilities:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["predicted_probabilities"][:, -1], color=colors["new_context"][0], linewidth=lw)
            for context in range(int(np.max(P["mode_number_of_contexts"]))):
                predicted_probs = P["predicted_probabilities"][:, context]
                idx = np.where(np.isfinite(predicted_probs))[0]
                if idx.size == 0:
                    continue
                t = int(idx[0])
                if t > 0:
                    predicted_probs[t-1] = P["predicted_probabilities"][t-1, -1]
                ax.plot(predicted_probs, color=colors["contexts"][context, :], linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("predicted probability")

            fig.savefig(os.path.join(self.fig_dir, "predicted_probabilities.png"))

        if self.plot_responsibilities:
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            for context in range(int(np.nanmax(P["mode_number_of_contexts"]))):
                ax[0].plot(P["known_context_responsibilities"][:, context], color=colors["contexts"][context, :], linewidth=lw)
            ax[0].set_xlim(0, num_trials)
            ax[0].set_ylim(-0.1, 1.1)
            ax[0].set_xticks([0, num_trials])
            ax[0].set_yticks([0, 1])
            ax[0].set_xlabel("trials")
            ax[0].set_ylabel("known context responsibility")

            ax[1].plot(P["novel_context_responsibility"], color=colors["new_context"][0], linewidth=lw)
            ax[1].set_xlim(0, num_trials)
            ax[1].set_ylim(-0.1, 1.1)
            ax[1].set_xticks([0, num_trials])
            ax[1].set_yticks([0, 1])
            ax[1].set_xlabel("trials")
            ax[1].set_ylabel("novel context responsibility")

            fig.savefig(os.path.join(self.fig_dir, "responsibilities.png"))

        if self.plot_stationary_probabilities:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["stationary_probabilities"][:, -1], color=colors["new_context"][0], linewidth=lw)
            for context in range(np.max(P["mode_number_of_contexts"])):
                ax.plot(P["stationary_probabilities"][:, context], color=colors["contexts"][context, :], linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([0.0, 1.0])
            ax.set_xlabel("trials")
            ax.set_ylabel("stationary context probability")

            fig.savefig(os.path.join(self.fig_dir, "stationary_probabilities.png"))

        if self.plot_retention_given_context:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.retention_values[0], self.retention_values[-1]]
            y_ticks = [0, self.retention_values[0], self.retention_values[-1]]
            self.plot_image(P["retention_given_context"], y_lims, y_ticks, colors["contexts"], ax=ax)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim([0, num_trials - 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("retention|context")

            fig.savefig(os.path.join(self.fig_dir, "retention.png"))

        if self.plot_drift_given_context:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.drift_values[0], self.drift_values[-1]]
            y_ticks = [0, self.drift_values[0], self.drift_values[-1]]
            self.plot_image(P["drift_given_context"], y_lims, y_ticks, colors["contexts"], ax=ax)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim([0, num_trials - 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("drift|context")

            fig.savefig(os.path.join(self.fig_dir, "drift.png"))

        if self.plot_bias_given_context:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.bias_values[0], self.bias_values[-1]]
            y_ticks = [0, self.bias_values[0], self.bias_values[-1]]
            self.plot_image(P["bias_given_context"], y_lims, y_ticks, colors["contexts"], ax=ax)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim([0, num_trials - 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("bias|context")

            fig.savefig(os.path.join(self.fig_dir, "bias.png"))

        if self.plot_global_transition_probabilities:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["global_transition_probabilities"][:, -1], color=colors["new_context"][0], linewidth=lw)
            for context in range(np.max(P["mode_number_of_contexts"])):
                ax.plot(P["global_transition_probabilities"][:, context], color=colors["contexts"][context, :], linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("global transition probability")

            fig.savefig(os.path.join(self.fig_dir, "global_transition_probabilities.png"))

        if self.plot_local_transition_probabilities:
            Cmax = int(np.max(P["mode_number_of_contexts"]))
            fig, ax = plt.subplots(1, Cmax, figsize=(6 * Cmax, 5))
            ax = np.atleast_1d(ax)

            for from_context in range(Cmax):
                ax[from_context].plot(
                    P["local_transition_probabilities"][from_context, -1, :],
                    color=colors["new_context"][0],
                    linewidth=lw,
                    label="to new context",
                )
                for to_context in range(Cmax):
                    ax[from_context].plot(
                        P["local_transition_probabilities"][from_context, to_context, :],
                        color=colors["contexts"][to_context, :],
                        linewidth=lw,
                        label=f"to context {to_context}",
                    )

                ax[from_context].set_title(f"from context {from_context}")
                ax[from_context].set_xlim(0, num_trials - 1)
                ax[from_context].set_ylim(-0.1, 1.1)
                ax[from_context].set_xticks([0, num_trials - 1])
                ax[from_context].set_yticks([0, 1])
                ax[from_context].set_xlabel("trials")
                ax[from_context].set_ylabel("local transition probability")
                ax[from_context].legend()

            fig.savefig(os.path.join(self.fig_dir, "local_transition_probabilities.png"))

        # ============================================================
        # Cue probabilities (A+B): Linien / Heatmap / TopK+Other
        #   ersetzt die alten 1D-Blöcke global_cue_probabilities/local_cue_probabilities
        # ============================================================
        if (self.plot_global_cue_probabilities or self.plot_local_cue_probabilities) and (self.cues is not None) and (len(self.cues) > 0):

            def _topk_indices(X_2d, K=5):
                # X_2d: (trials, cues)
                m = np.nanmean(X_2d, axis=0)
                m = np.where(np.isfinite(m), m, -np.inf)
                K = min(K, X_2d.shape[1])
                return np.argsort(m)[::-1][:K]

            def _plot_global_lines(Pa, Pb, fname):
                fig, ax = plt.subplots(1, 2, figsize=(12, 5))
                for q in range(Pa.shape[1]):
                    ax[0].plot(Pa[:, q], linewidth=lw, color=colors["cues_a"][q], label=f"A:{q}")
                for q in range(Pb.shape[1]):
                    ax[1].plot(Pb[:, q], linewidth=lw, color=colors["cues_b"][q], label=f"B:{q}")

                for k in [0, 1]:
                    ax[k].set_xlim(0, num_trials - 1)
                    ax[k].set_ylim(-0.05, 1.05)
                    ax[k].set_xticks([0, num_trials - 1])
                    ax[k].set_xlabel("trials")
                    ax[k].set_ylabel("probability")

                ax[0].set_title("Global cue probabilities (A) - lines")
                ax[1].set_title("Global cue probabilities (B) - lines")
                ax[0].legend(fontsize=8)
                ax[1].legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            def _plot_global_heatmap(Pa, Pb, fname):
                fig, ax = plt.subplots(1, 2, figsize=(12, 5))
                im0 = ax[0].imshow(Pa.T, aspect="auto", origin="lower")
                im1 = ax[1].imshow(Pb.T, aspect="auto", origin="lower")

                ax[0].set_title("Global cue probabilities (A) - heatmap")
                ax[1].set_title("Global cue probabilities (B) - heatmap")
                ax[0].set_xlabel("trials")
                ax[1].set_xlabel("trials")
                ax[0].set_ylabel("cue A")
                ax[1].set_ylabel("cue B")
                ax[0].set_xticks([0, num_trials - 1])
                ax[1].set_xticks([0, num_trials - 1])
                fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)
                fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            def _plot_global_topk(Pa, Pb, fname, K=5):
                fig, ax = plt.subplots(1, 2, figsize=(12, 5))

                idx_a = _topk_indices(Pa, K=K)
                idx_b = _topk_indices(Pb, K=K)

                for q in idx_a:
                    ax[0].plot(Pa[:, q], linewidth=lw, color=colors["cues_a"][q], label=f"A:{q}")
                other_a = 1.0 - np.nansum(Pa[:, idx_a], axis=1)
                ax[0].plot(np.clip(other_a, 0.0, 1.0), linewidth=lw, label="A:other")

                for q in idx_b:
                    ax[1].plot(Pb[:, q], linewidth=lw, color=colors["cues_b"][q], label=f"B:{q}")
                other_b = 1.0 - np.nansum(Pb[:, idx_b], axis=1)
                ax[1].plot(np.clip(other_b, 0.0, 1.0), linewidth=lw, label="B:other")

                for k in [0, 1]:
                    ax[k].set_xlim(0, num_trials - 1)
                    ax[k].set_ylim(-0.05, 1.05)
                    ax[k].set_xticks([0, num_trials - 1])
                    ax[k].set_xlabel("trials")
                    ax[k].set_ylabel("probability")
                    ax[k].legend(fontsize=8)

                ax[0].set_title(f"Global cue probabilities (A) - top{len(idx_a)}+other")
                ax[1].set_title(f"Global cue probabilities (B) - top{len(idx_b)}+other")
                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            def _plot_local_lines(La, Lb, fname):
                # La/Lb: (Cmax, cues, trials)
                Cmax = La.shape[0]
                fig, ax = plt.subplots(Cmax, 2, figsize=(12, 3 * Cmax))
                ax = np.atleast_2d(ax)

                for c in range(Cmax):
                    for q in range(La.shape[1]):
                        ax[c, 0].plot(La[c, q, :], linewidth=lw, color=colors["cues_a"][q], label=f"A:{q}" if c == 0 else None)
                    for q in range(Lb.shape[1]):
                        ax[c, 1].plot(Lb[c, q, :], linewidth=lw, color=colors["cues_b"][q], label=f"B:{q}" if c == 0 else None)

                    ax[c, 0].set_title(f"Context {c} (A) - lines")
                    ax[c, 1].set_title(f"Context {c} (B) - lines")
                    ax[c, 0].set_xlim(0, num_trials - 1)
                    ax[c, 1].set_xlim(0, num_trials - 1)
                    ax[c, 0].set_ylim(-0.05, 1.05)
                    ax[c, 1].set_ylim(-0.05, 1.05)
                    ax[c, 0].set_xticks([0, num_trials - 1])
                    ax[c, 1].set_xticks([0, num_trials - 1])
                    ax[c, 0].set_xlabel("trials")
                    ax[c, 1].set_xlabel("trials")
                    ax[c, 0].set_ylabel("probability")
                    ax[c, 1].set_ylabel("probability")

                ax[0, 0].legend(fontsize=8)
                ax[0, 1].legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            def _plot_local_heatmap(La, Lb, fname):
                Cmax = La.shape[0]
                fig, ax = plt.subplots(Cmax, 2, figsize=(12, 3 * Cmax))
                ax = np.atleast_2d(ax)

                for c in range(Cmax):
                    im0 = ax[c, 0].imshow(La[c, :, :], aspect="auto", origin="lower")
                    im1 = ax[c, 1].imshow(Lb[c, :, :], aspect="auto", origin="lower")
                    ax[c, 0].set_title(f"Context {c} (A) - heatmap")
                    ax[c, 1].set_title(f"Context {c} (B) - heatmap")
                    ax[c, 0].set_xlabel("trials")
                    ax[c, 1].set_xlabel("trials")
                    ax[c, 0].set_ylabel("cue A")
                    ax[c, 1].set_ylabel("cue B")
                    ax[c, 0].set_xticks([0, num_trials - 1])
                    ax[c, 1].set_xticks([0, num_trials - 1])
                    fig.colorbar(im0, ax=ax[c, 0], fraction=0.046, pad=0.04)
                    fig.colorbar(im1, ax=ax[c, 1], fraction=0.046, pad=0.04)

                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            def _plot_local_topk(La, Lb, fname, K=5):
                Cmax = La.shape[0]
                fig, ax = plt.subplots(Cmax, 2, figsize=(12, 3 * Cmax))
                ax = np.atleast_2d(ax)

                for c in range(Cmax):
                    Pa = La[c, :, :].T  # (trials, cuesA)
                    Pb = Lb[c, :, :].T  # (trials, cuesB)
                    idx_a = _topk_indices(Pa, K=K)
                    idx_b = _topk_indices(Pb, K=K)

                    for q in idx_a:
                        ax[c, 0].plot(Pa[:, q], linewidth=lw, color=colors["cues_a"][q], label=f"A:{q}" if c == 0 else None)
                    other_a = 1.0 - np.nansum(Pa[:, idx_a], axis=1)
                    ax[c, 0].plot(np.clip(other_a, 0.0, 1.0), linewidth=lw, label="A:other" if c == 0 else None)

                    for q in idx_b:
                        ax[c, 1].plot(Pb[:, q], linewidth=lw, color=colors["cues_b"][q], label=f"B:{q}" if c == 0 else None)
                    other_b = 1.0 - np.nansum(Pb[:, idx_b], axis=1)
                    ax[c, 1].plot(np.clip(other_b, 0.0, 1.0), linewidth=lw, label="B:other" if c == 0 else None)

                    ax[c, 0].set_title(f"Context {c} (A) - top{len(idx_a)}+other")
                    ax[c, 1].set_title(f"Context {c} (B) - top{len(idx_b)}+other")
                    ax[c, 0].set_xlim(0, num_trials - 1)
                    ax[c, 1].set_xlim(0, num_trials - 1)
                    ax[c, 0].set_ylim(-0.05, 1.05)
                    ax[c, 1].set_ylim(-0.05, 1.05)
                    ax[c, 0].set_xticks([0, num_trials - 1])
                    ax[c, 1].set_xticks([0, num_trials - 1])
                    ax[c, 0].set_xlabel("trials")
                    ax[c, 1].set_xlabel("trials")
                    ax[c, 0].set_ylabel("probability")
                    ax[c, 1].set_ylabel("probability")

                ax[0, 0].legend(fontsize=8)
                ax[0, 1].legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(self.fig_dir, fname))

            # --- Global plots (3 Varianten) ---
            if self.plot_global_cue_probabilities:
                Pa = P["global_cue_probabilities_a"]  # (trials, cuesA)
                Pb = P["global_cue_probabilities_b"]  # (trials, cuesB)
                _plot_global_lines(Pa, Pb, "global_cue_probabilities_lines_AB.png")
                _plot_global_heatmap(Pa, Pb, "global_cue_probabilities_heatmap_AB.png")
                _plot_global_topk(Pa, Pb, "global_cue_probabilities_topk_AB.png", K=5)

            # --- Local plots (3 Varianten) ---
            if self.plot_local_cue_probabilities:
                La = P["local_cue_probabilities_a"][:, :, :, 0] if P["local_cue_probabilities_a"].ndim == 4 else P["local_cue_probabilities_a"]
                Lb = P["local_cue_probabilities_b"][:, :, :, 0] if P["local_cue_probabilities_b"].ndim == 4 else P["local_cue_probabilities_b"]
                # expected shape after integrate_over_runs: (Cmax, cues, trials)
                _plot_local_lines(La, Lb, "local_cue_probabilities_lines_AB.png")
                _plot_local_heatmap(La, Lb, "local_cue_probabilities_heatmap_AB.png")
                _plot_local_topk(La, Lb, "local_cue_probabilities_topk_AB.png", K=5)

        if self.plot_state:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.state_values[0], self.state_values[-1]]
            y_ticks = [-1, 0, 1]
            self.plot_image(P["state"][..., None], y_lims, y_ticks, colors["marginal"], ax=ax)
            n_pixels = len(self.state_values)
            ax.plot(self.map_to_pixel_space(n_pixels, y_lims, P["average_state"]), color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim(0, num_trials - 1)
            ax.set_xlabel("trials")
            ax.set_ylabel("state")

            fig.savefig(os.path.join(self.fig_dir, "state.png"))

        if self.plot_average_state:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["average_state"], color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xlim([0, num_trials])
            ax.set_ylim([-1.5, 1.5])
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("average state")

            fig.savefig(os.path.join(self.fig_dir, "average_state.png"))

        if self.plot_bias:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.bias_values[0], self.bias_values[-1]]
            y_ticks = [-1, 0, 1]
            self.plot_image(P["bias"], y_lims, y_ticks, colors["marginal"], ax=ax)
            n_pixels = len(self.bias_values)
            ax.plot(self.map_to_pixel_space(n_pixels, y_lims, P["average_bias"]), color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim(0, num_trials - 1)
            ax.set_xlabel("trials")
            ax.set_ylabel("bias")

            fig.savefig(os.path.join(self.fig_dir, "bias.png"))

        if self.plot_average_bias:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["average_bias"], color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xlim(0, num_trials - 1)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xticks([0, num_trials - 1])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("average bias")

            fig.savefig(os.path.join(self.fig_dir, "average_bias.png"))

        if self.plot_state_feedback:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            y_lims = [self.state_feedback_values[0], self.state_feedback_values[-1]]
            y_ticks = [-1, 0, 1]
            self.plot_image(P["state_feedback"], y_lims, y_ticks, colors["marginal"], ax=ax)
            n_pixels = len(self.state_feedback_values)
            ax.plot(self.map_to_pixel_space(n_pixels, y_lims, P["average_state_feedback"]), color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xticks([0, num_trials - 1])
            ax.set_xticklabels([1, num_trials])
            ax.set_xlim([0, num_trials - 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("state feedback")

            fig.savefig(os.path.join(self.fig_dir, "state_feedback.png"))

        if self.plot_explicit_component:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["explicit_component"], color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("explicit component fo adaptation")

            fig.savefig(os.path.join(self.fig_dir, "explicit_component.png"))

        if self.plot_implicit_component:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["implicit_component"], color=colors["mean_of_marginal"], linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("implicit component fo adaptation")

            fig.savefig(os.path.join(self.fig_dir, "implicit_component.png"))

        if self.plot_Kalman_gain_given_cstar1:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["Kalman_gain_given_cstar1"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("Kalman_gain|c^*")
            ax.set_title("c^* is the context with the highest responsibility")

            fig.savefig(os.path.join(self.fig_dir, "Kalman_gain_given_cstar1.png"))

        if self.plot_predicted_probability_cstar1:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["predicted_probability_cstar1"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("predicted probability (c^*)")
            ax.set_title("c^* is the context with the highest responsibility")

            fig.savefig(os.path.join(self.fig_dir, "predicted_probability_cstar1.png"))

        if self.plot_state_given_cstar1:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["state_given_cstar1"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("E[state|c^*]")
            ax.set_title("c^* is the context with the highest responsibility")

            fig.savefig(os.path.join(self.fig_dir, "state_given_cstar1.png"))

        if self.plot_Kalman_gain_given_cstar2:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["Kalman_gain_given_cstar2"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("Kalman_gain|c^*")
            ax.set_title("c^* is the context with the highest predicted probability on the next trial")

            fig.savefig(os.path.join(self.fig_dir, "Kalman_gain_given_cstar2.png"))

        if self.plot_state_given_cstar2:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["state_given_cstar2"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("E[state|c^*]")
            ax.set_title("c^* is the context with the highest predicted probability on the next trial")

            fig.savefig(os.path.join(self.fig_dir, "state_given_cstar2.png"))

        if self.plot_predicted_probability_cstar3:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["predicted_probability_cstar3"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("predicted probability (c^*)")
            ax.set_title("c^* is the context with the highest predicted probability")

            fig.savefig(os.path.join(self.fig_dir, "predicted_probability_cstar3.png"))

        if self.plot_state_given_cstar3:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.plot(P["state_given_cstar3"], color="k", linewidth=lw)
            ax.set_xlim(0, num_trials)
            ax.set_ylim(-0.1, 1.1)
            ax.set_xticks([0, num_trials])
            ax.set_yticks([-1, 0, 1])
            ax.set_xlabel("trials")
            ax.set_ylabel("E[state|c^*]")
            ax.set_title("c^* is the context with the highest predicted probability")

            fig.savefig(os.path.join(self.fig_dir, "state_given_cstar3.png"))
   
    def plot_image(
        self, 
        X: np.ndarray, 
        y_lim: List[float], 
        y_ticks: List[float], 
        rgb_colors: List[List[float]], 
        ax=None
    ):
        if ax is None:
            ax = plt.gca()
        data = np.zeros((X.shape[0], X.shape[1], 3))
        for context in range(X.shape[2]):
            mx = np.nanmax(X[:, :, context])
            if (not np.isfinite(mx)) or (mx <= 0):
                continue
            intensity = X[:, :, context] / mx
            for rgb in range(3):
                data[:, :, rgb] = np.nansum(
                    np.concatenate([data[:, :, rgb][..., None], ((1-rgb_colors[context][rgb]) * intensity)[..., None]], axis=2), 
                    axis=2
                )
        if y_lim[0] < y_lim[1]:
            data = data[::-1]
        data = 1 - data
        data = np.clip(data, 0.0, 1.0)
        
        ax.imshow(data)
        n_pixels = X.shape[0]
        y_ticks_pixels = self.map_to_pixel_space(n_pixels, y_lim, y_ticks)
        y_ticks_pixels = np.sort(y_ticks_pixels)
        y_ticks = np.sort(y_ticks)[::-1]
        
        ax.set_yticks(y_ticks_pixels)
        ax.set_yticklabels(y_ticks)
    
    def map_to_pixel_space(self, n_pixels: int, lims: List[float], y_ticks: List[float]):
        lims = np.sort(lims)[::-1]
        y_ticks = np.array(y_ticks, dtype=float)
        y_ticks_pixels = (n_pixels - 1) * ((y_ticks - lims[0]) / (lims[1] - lims[0]))
        return y_ticks_pixels

    

    def colors(self):
        C = {}
        C["contexts"] = np.array([
            [0.1216, 0.4706, 0.7059],
            [0.8902, 0.1020, 0.1098],
            [1.0000, 0.4980, 0.0000],
            [0.2000, 0.6275, 0.1725],
            [0.9843, 0.6039, 0.6000],
            [0.8902, 0.1020, 0.1098],
            [0.9922, 0.7490, 0.4353],
            [1.0000, 0.4980, 0.0000],
        ])
        C["new_context"] = [[0.7, 0.7, 0.7]]
        C["marginal"] = [[208/255, 149/255, 213/255]]
        C["mean_of_marginal"] = [54/255, 204/255, 255/255]

        if (self.cues is not None) and len(self.cues) > 0:
            cues = np.asarray(self.cues)
            max_a = int(np.max(cues[:, 0]))
            max_b = int(np.max(cues[:, 1]))

            cmap_a = get_cmap("copper", max_a + 1)
            C["cues_a"] = np.array([cmap_a(i)[:3] for i in range(max_a + 1)])

            cmap_b = get_cmap("copper", max_b + 1 if max_b >= 0 else 1)
            C["cues_b"] = np.array([cmap_b(i)[:3] for i in range(max_b + 1)]) if max_b >= 0 else np.zeros((1, 3))

        return C

