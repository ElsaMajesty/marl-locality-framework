# MARL Locality Framework

Implementation of **"A Unified Framework for Locality in Scalable MARL"** (arXiv:2602.16966)

## Paper Summary

This repository implements the core theoretical framework from the paper:

- **H^π = E^s + E^a · Π(π)** decomposition of policy-induced interdependence matrix
- **Spectral condition** ρ(H^π) < 1 for exponential decay property (EDP)
- **Locality-optimality tradeoff** analysis
- **Block-coordinate policy improvement** with convergence guarantees

## Key Components

### 1. InterdependenceMatrix
Implements the decomposition:
- `E^s`: State sensitivity matrix (environment inherent)
- `E^a`: Action sensitivity matrix (environment inherent)
- `Π(π)`: Policy sensitivity matrix (policy-dependent)

### 2. SpectralLocalityChecker
Verifies the spectral condition:
- Computes spectral radius ρ(H^π)
- Compares with traditional norm-based conditions
- Shows spectral condition is strictly tighter

### 3. LocalBlockCoordinatePolicyImprovement
Implements the training algorithm:
- Partitions agents into local blocks
- Joint optimization within blocks
- Sequential update across blocks
- Convergence guarantees when ρ(H^π) < 1

### 4. SmoothPolicyNetwork
Neural network policy with explicit smoothness control:
- Spectral normalization for Lipschitz constraints
- Configurable smoothness level
- Differentiable policy sensitivity estimation

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install numpy scipy torch
```

## Usage

```bash
python marl_locality_framework.py
```

This runs two demonstrations:
1. **Spectral Condition vs Norm Condition**: Shows spectral condition is tighter
2. **Locality-Optimality Tradeoff**: Demonstrates the fundamental tradeoff

## Demo Output

### Spectral Condition Verification

```
Policy Smoothness: 0.1
  Spectral Radius ρ(H^π): 0.5904
  Norm Bound ||E^s|| + ||E^a||·||Π||: 0.8657
  Spectral Condition Holds: True
  Norm Condition Holds: True
  Tightness Ratio: 0.6820
```

**Key Insight**: Smooth policy (small Π(π)) can satisfy spectral condition even with strong environment coupling.

### Locality-Optimality Tradeoff

| Lipschitz | Sensitivity | Expected Performance | Locality |
|-----------|-------------|---------------------|----------|
| 0.10      | 0.0514      | Low                 | Strong   |
| 0.50      | 0.1542      | Low                 | Strong   |
| 1.00      | 0.4499      | Medium              | Strong   |
| 2.00      | 0.5847      | High                | Strong   |
| 5.00      | 2.0379      | High                | Weak     |

**Tradeoff**: Smooth policy → Strong locality → Limited expressiveness vs Sharp policy → Weak locality → Better optimality.

## Theory Highlights

### Policy-Dependent Locality

The paper's core insight is that **locality can be policy-dependent**:
- Traditional EDP conditions are based on worst-case environment bounds
- A smooth policy (small Π(π)) can induce locality even when environment has strong action coupling
- This exposes a fundamental **locality-optimality tradeoff**

### Spectral vs Norm Condition

The spectral condition ρ(H^π) < 1 is:
- **Tighter** than norm condition ||E^s|| + ||E^a||·||Π|| < 1
- **Necessar**y and sufficient for exponential decay
- **Exploits** the spectral structure of H^π

### Practical Implications

1. **Design Principle**: Use entropy regularization or Lipschitz constraints to enforce smooth policies
2. **Scalability**: Block-coordinate updates enable scaling to large agent populations
3. **Flexibility**: Can handle varying degrees of environment coupling

## Additional Implementation: LEAFE Framework

This repository also includes an implementation of **LEAFE** (Learning Feedback-Grounded Agency from Reflective Experience) from arXiv:2603.16843.

### LEAFE Components

1. **FeedbackSummarizer**: Extracts actionable experience from failed trajectories
2. **ReflectiveExplorer**: Backtracks to decision points and explores alternatives
3. **ExperienceDistiller**: Distills experiences into model via SFT
4. **LEAFEFramework**: Main training loop optimizing Pass@k

See `README_LEAFE.md` for detailed documentation.

## Paper References

### MARL Locality
```bibtex
@article{chakraborty2026locality,
  title={A Unified Framework for Locality in Scalable MARL},
  author={Chakraborty, Sourav and Rege, Amit Kiran and Monteleoni, Claire and Chen, Lijun},
  journal={arXiv preprint arXiv:2602.16966},
  year={2026}
}
```

### LEAFE
```bibtex
@article{ge2026leafe,
  title={Internalizing Agency from Reflective Experience},
  author={Ge, Rui and Fu, Yichao and Qian, Yuyang and Su, Junda and Zhao, Yiming and Zhao, Peng and Zhang, Hao},
  journal={arXiv preprint arXiv:2603.16843},
  year={2026}
}
```

## Author

Elsa (西安交通大学人工智能学院)

## License

MIT License