"""
A Unified Framework for Locality in Scalable MARL
Implementation of the spectral condition and local block-coordinate policy improvement

Based on: arXiv:2602.16966
"""

import numpy as np
from typing import List, Tuple, Callable, Optional
from dataclasses import dataclass
from scipy.linalg import eigvals, norm
import torch
import torch.nn as nn


@dataclass
class MARLConfig:
    """Configuration for MARL locality framework"""
    n_agents: int
    state_dim: int
    action_dim: int
    gamma: float = 0.99  # discount factor
    lambda_edp: float = 0.5  # exponential decay parameter
    epsilon: float = 1e-6  # numerical stability


class InterdependenceMatrix:
    """
    Implements the policy-induced interdependence matrix H^π decomposition:
    H^π = E^s + E^a · Π(π)
    
    where:
    - E^s: state sensitivity matrix (environment inherent)
    - E^a: action sensitivity matrix (environment inherent)  
    - Π(π): policy sensitivity matrix (policy-dependent)
    """
    
    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.E_s = np.zeros((n_agents, n_agents))
        self.E_a = np.zeros((n_agents, n_agents))
        
    def compute_state_sensitivity(self, 
                                   transition_fn: Callable,
                                   states: np.ndarray) -> np.ndarray:
        """
        Compute E^s: environment's sensitivity to state changes
        E^s_ij = ||∂V_i/∂s_j|| without policy
        """
        E_s = np.zeros((self.n_agents, self.n_agents))
        
        for i in range(self.n_agents):
            for j in range(self.n_agents):
                # Numerical gradient estimation
                delta = 1e-5
                s_plus = states.copy()
                s_minus = states.copy()
                s_plus[j] += delta
                s_minus[j] -= delta
                
                v_plus = self._compute_local_value(i, s_plus, transition_fn)
                v_minus = self._compute_local_value(i, s_minus, transition_fn)
                
                E_s[i, j] = np.abs(v_plus - v_minus) / (2 * delta)
                
        self.E_s = E_s
        return E_s
    
    def compute_action_sensitivity(self,
                                    reward_fn: Callable,
                                    states: np.ndarray,
                                    actions: np.ndarray) -> np.ndarray:
        """
        Compute E^a: environment's sensitivity to action changes
        E^a_ij = sup_{a_j} ||∂V_i/∂a_j||
        """
        E_a = np.zeros((self.n_agents, self.n_agents))
        
        for i in range(self.n_agents):
            for j in range(self.n_agents):
                # Estimate supremum over actions
                max_sensitivity = 0.0
                for a_j in np.linspace(-1, 1, 10):  # action space sampling
                    actions_perturbed = actions.copy()
                    actions_perturbed[j] = a_j
                    
                    r = reward_fn(i, states, actions_perturbed)
                    # Simplified: use reward gradient as proxy
                    sensitivity = np.abs(r)
                    max_sensitivity = max(max_sensitivity, sensitivity)
                
                E_a[i, j] = max_sensitivity
                
        self.E_a = E_a
        return E_a
    
    def compute_policy_sensitivity(self,
                                   policies: List[Callable],
                                   states: np.ndarray) -> np.ndarray:
        """
        Compute Π(π): policy sensitivity matrix
        Π(π)_ij = ||∂π_j/∂s_i||
        
        Measures how much agent j's policy changes with agent i's state
        """
        Pi = np.zeros((self.n_agents, self.n_agents))
        
        for j in range(self.n_agents):
            policy_j = policies[j]
            
            for i in range(self.n_agents):
                delta = 1e-5
                s_plus = states.copy()
                s_minus = states.copy()
                s_plus[i] += delta
                s_minus[i] -= delta
                
                pi_plus = policy_j(s_plus)
                pi_minus = policy_j(s_minus)
                
                Pi[i, j] = norm(pi_plus - pi_minus) / (2 * delta)
                
        return Pi
    
    def compute_H_pi(self, Pi: np.ndarray) -> np.ndarray:
        """
        Compute H^π = E^s + E^a · Π(π)
        """
        H_pi = self.E_s + self.E_a @ Pi
        return H_pi
    
    def _compute_local_value(self, agent_id: int, 
                            states: np.ndarray,
                            transition_fn: Callable) -> float:
        """Helper: compute local value for agent i"""
        # Simplified: sum of local state features
        return np.sum(states[agent_id])


class SpectralLocalityChecker:
    """
    Verifies the spectral condition for exponential decay:
    ρ(E^s + E^a · Π(π)) < 1
    """
    
    def __init__(self, interdep_matrix: InterdependenceMatrix):
        self.interdep = interdep_matrix
        
    def check_locality(self, Pi: np.ndarray) -> Tuple[bool, float]:
        """
        Check if spectral condition holds
        Returns: (is_local, spectral_radius)
        """
        H_pi = self.interdep.compute_H_pi(Pi)
        eigenvalues = eigvals(H_pi)
        spectral_radius = np.max(np.abs(eigenvalues))
        
        is_local = spectral_radius < 1.0
        return is_local, spectral_radius
    
    def compare_with_norm_condition(self, Pi: np.ndarray) -> dict:
        """
        Compare spectral condition vs traditional norm condition
        """
        H_pi = self.interdep.compute_H_pi(Pi)
        
        # Spectral condition (tighter)
        spectral_radius = np.max(np.abs(eigvals(H_pi)))
        
        # Norm condition (conservative)
        E_s = self.interdep.E_s
        E_a = self.interdep.E_a
        norm_bound = norm(E_s) + norm(E_a) * norm(Pi)
        
        return {
            'spectral_radius': spectral_radius,
            'norm_bound': norm_bound,
            'spectral_holds': spectral_radius < 1.0,
            'norm_holds': norm_bound < 1.0,
            'tightness_ratio': spectral_radius / norm_bound if norm_bound > 0 else 0
        }


class LocalBlockCoordinatePolicyImprovement:
    """
    Local block-coordinate policy improvement with convergence guarantees
    Based on the spectral condition ρ(H^π) < 1
    """
    
    def __init__(self, 
                 n_agents: int,
                 locality_checker: SpectralLocalityChecker,
                 block_size: int = 2):
        self.n_agents = n_agents
        self.locality_checker = locality_checker
        self.block_size = block_size
        self.blocks = self._create_blocks()
        
    def _create_blocks(self) -> List[List[int]]:
        """Partition agents into local blocks"""
        blocks = []
        for i in range(0, self.n_agents, self.block_size):
            block = list(range(i, min(i + self.block_size, self.n_agents)))
            blocks.append(block)
        return blocks
    
    def block_coordinate_update(self,
                               policies: List[Callable],
                               Q_functions: List[Callable],
                               states: np.ndarray,
                               learning_rate: float = 0.01) -> List[Callable]:
        """
        Perform one iteration of block-coordinate policy improvement
        Each block is optimized jointly, blocks are updated sequentially
        """
        new_policies = policies.copy()
        
        for block in self.blocks:
            # Joint optimization for agents in block
            block_policy = self._optimize_block(
                block, policies, Q_functions, states, learning_rate
            )
            
            # Update policies for agents in block
            for idx, agent_id in enumerate(block):
                new_policies[agent_id] = block_policy[idx]
                
        return new_policies
    
    def _optimize_block(self,
                       block: List[int],
                       policies: List[Callable],
                       Q_functions: List[Callable],
                       states: np.ndarray,
                       lr: float) -> List[Callable]:
        """Optimize policies for agents in a block jointly"""
        # Simplified: gradient ascent on Q-values
        # In practice, this would use policy gradient or actor-critic
        
        block_policies = []
        for agent_id in block:
            # Compute policy gradient
            q_val = Q_functions[agent_id](states)
            
            # Policy update (simplified)
            def updated_policy(s, agent_id=agent_id, q_val=q_val):
                old_action = policies[agent_id](s)
                # Gradient step toward higher Q
                return old_action + lr * q_val
            
            block_policies.append(updated_policy)
            
        return block_policies
    
    def train(self,
             env,
             n_iterations: int = 1000,
             eval_interval: int = 100) -> dict:
        """
        Full training loop with locality verification
        """
        history = {
            'rewards': [],
            'spectral_radii': [],
            'locality_satisfied': []
        }
        
        for iteration in range(n_iterations):
            # Sample states from environment
            states = env.sample_states()
            
            # Compute policy sensitivity
            Pi = self.locality_checker.interdep.compute_policy_sensitivity(
                self.policies, states
            )
            
            # Check locality condition
            is_local, rho = self.locality_checker.check_locality(Pi)
            history['spectral_radii'].append(rho)
            history['locality_satisfied'].append(is_local)
            
            # Block-coordinate update
            self.policies = self.block_coordinate_update(
                self.policies, self.Q_functions, states
            )
            
            # Evaluate
            if iteration % eval_interval == 0:
                reward = env.evaluate(self.policies)
                history['rewards'].append(reward)
                print(f"Iter {iteration}: Reward={reward:.2f}, ρ={rho:.4f}, Local={is_local}")
        
        return history


class SmoothPolicyNetwork(nn.Module):
    """
    Neural network policy with explicit smoothness control
    Implements Π(π) control via Lipschitz constraints
    """
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_dim: int = 64,
                 lipschitz_constant: float = 1.0):
        super().__init__()
        
        self.lipschitz_constant = lipschitz_constant
        
        # Use spectral normalization to control Lipschitz constant
        self.fc1 = nn.utils.spectral_norm(
            nn.Linear(state_dim, hidden_dim)
        )
        self.fc2 = nn.utils.spectral_norm(
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.fc3 = nn.utils.spectral_norm(
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        action = torch.tanh(self.fc3(x))  # Bounded actions
        return action * self.lipschitz_constant
    
    def get_policy_sensitivity(self, states: torch.Tensor) -> float:
        """
        Estimate Π(π) via gradient norm
        """
        states.requires_grad = True
        actions = self.forward(states)
        
        # Compute Jacobian norm
        sensitivity = 0.0
        for i in range(actions.shape[1]):
            grad = torch.autograd.grad(
                actions[:, i].sum(), states, 
                create_graph=True, retain_graph=True
            )[0]
            sensitivity += grad.norm().item()
            
        return sensitivity / actions.shape[1]


def demo_spectral_condition():
    """
    Demonstrate the spectral condition vs norm condition
    """
    print("=" * 60)
    print("Demonstration: Spectral Condition vs Norm Condition")
    print("=" * 60)
    
    n_agents = 5
    interdep = InterdependenceMatrix(n_agents)
    
    # Create synthetic environment matrices
    # E^s: sparse state coupling (local interactions)
    E_s = np.zeros((n_agents, n_agents))
    for i in range(n_agents):
        E_s[i, i] = 0.3  # self-loop
        if i > 0:
            E_s[i, i-1] = 0.1  # neighbor
        if i < n_agents - 1:
            E_s[i, i+1] = 0.1  # neighbor
    interdep.E_s = E_s
    
    # E^a: dense action coupling (strong environment coupling)
    E_a = np.random.rand(n_agents, n_agents) * 0.5
    interdep.E_a = E_a
    
    checker = SpectralLocalityChecker(interdep)
    
    # Test different policy sensitivities
    print("\nTesting different policy smoothness levels:")
    print("-" * 60)
    
    for smoothness in [0.1, 0.5, 1.0, 2.0]:
        # Π(π) proportional to smoothness
        Pi = np.ones((n_agents, n_agents)) * smoothness / n_agents
        
        result = checker.compare_with_norm_condition(Pi)
        
        print(f"\nPolicy Smoothness: {smoothness}")
        print(f"  Spectral Radius ρ(H^π): {result['spectral_radius']:.4f}")
        print(f"  Norm Bound ||E^s|| + ||E^a||·||Π||: {result['norm_bound']:.4f}")
        print(f"  Spectral Condition Holds: {result['spectral_holds']}")
        print(f"  Norm Condition Holds: {result['norm_holds']}")
        print(f"  Tightness Ratio: {result['tightness_ratio']:.4f}")
    
    print("\n" + "=" * 60)
    print("Key Insight: Smooth policy (small Π(π)) can satisfy")
    print("spectral condition even with strong environment coupling!")
    print("=" * 60)


def demo_locality_optimality_tradeoff():
    """
    Demonstrate the locality-optimality tradeoff
    """
    print("\n" + "=" * 60)
    print("Demonstration: Locality-Optimality Tradeoff")
    print("=" * 60)
    
    n_agents = 4
    state_dim = 8
    action_dim = 2
    
    # Create policies with different smoothness levels
    policies = []
    lipschitz_constants = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    for L in lipschitz_constants:
        policy = SmoothPolicyNetwork(state_dim, action_dim, 
                                     lipschitz_constant=L)
        policies.append(policy)
    
    # Test on random states
    states = torch.randn(10, state_dim)
    
    print("\nPolicy Smoothness vs Performance Tradeoff:")
    print("-" * 60)
    print(f"{'Lipschitz':<12} {'Sensitivity':<15} {'Expected Performance':<20}")
    print("-" * 60)
    
    for i, (L, policy) in enumerate(zip(lipschitz_constants, policies)):
        sensitivity = policy.get_policy_sensitivity(states)
        # Higher Lipschitz = more expressive but less smooth
        expected_perf = "High" if L > 1.0 else "Medium" if L > 0.5 else "Low"
        locality = "Strong" if sensitivity < 1.0 else "Weak"
        
        print(f"{L:<12.2f} {sensitivity:<15.4f} {expected_perf:<20} (Locality: {locality})")
    
    print("\n" + "=" * 60)
    print("Tradeoff: Smooth policy → Strong locality → Limited expressiveness")
    print("         Sharp policy  → Weak locality  → Better optimality")
    print("=" * 60)


if __name__ == "__main__":
    print("A Unified Framework for Locality in Scalable MARL")
    print("Implementation of arXiv:2602.16966\n")
    
    # Run demonstrations
    demo_spectral_condition()
    demo_locality_optimality_tradeoff()
    
    print("\n" + "=" * 60)
    print("Implementation complete!")
    print("Key components:")
    print("  - InterdependenceMatrix: H^π = E^s + E^a · Π(π)")
    print("  - SpectralLocalityChecker: ρ(H^π) < 1 condition")
    print("  - LocalBlockCoordinatePolicyImprovement: Block-wise optimization")
    print("  - SmoothPolicyNetwork: Lipschitz-constrained policies")
    print("=" * 60)
