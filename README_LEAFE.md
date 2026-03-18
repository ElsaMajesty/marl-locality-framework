# LEAFE: Learning Feedback-Grounded Agency from Reflective Experience

Implementation of **"Internalizing Agency from Reflective Experience"** (arXiv:2603.16843)

## Paper Summary

**Problem**: Outcome-driven RL methods (e.g., GRPO) optimize final success signals, leading to **distribution sharpening** - policies become better at reproducing narrow successful behaviors but fail to improve feedback-grounded agency for expanding problem-solving capacity (Pass@k).

**Solution**: LEAFE internalizes recovery agency from reflective experience through:
1. **Feedback Summarization**: Convert environment feedback into actionable experience
2. **Reflective Exploration**: Backtrack to decision points and explore alternative branches
3. **Experience Distillation**: SFT on experience-guided corrections

**Results**: Up to 14% improvement on Pass@128 over GRPO and Early Experience baselines.

## Core Framework

### 1. FeedbackSummarizer
Extracts actionable experience from failed trajectories:
- Analyzes feedback patterns (errors, warnings, timeouts)
- Builds context from previous decisions
- Generates correction suggestions
- Computes confidence scores

```python
experience = summarizer.summarize(trajectory, failed_step)
# Returns: Experience(context, mistake, correction, confidence)
```

### 2. ReflectiveExplorer
Explores alternative branches via backtracking:
- Identifies critical decision points (where mistakes occurred)
- Backtracks to earlier states
- Generates revised actions based on experience
- Explores multiple alternatives

```python
alt_trajectories = explorer.explore(failed_trajectory, env, policy)
# Returns: List of successful alternative trajectories
```

### 3. ExperienceDistiller
Distills experiences into model via SFT:
- Collects experiences from successful/failed trajectories
- Converts to training format (instruction → output)
- Performs supervised fine-tuning
- Updates policy for better recovery

```python
training_data = distiller.prepare_training_data(experiences)
new_policy = distiller.distill(training_data, epochs=3)
```

### 4. LEAFEFramework (Main)
Integrates all components:

```python
leafe = LEAFEFramework(summarizer, explorer, distiller)
final_policy, metrics = leafe.train(
    tasks=tasks,
    environment=env,
    base_policy=policy,
    num_iterations=100,
    k_values=[1, 8, 32, 128]
)
```

## Key Differences from Outcome-Driven RL

| Aspect | Outcome-Driven (GRPO) | LEAFE |
|--------|----------------------|-------|
| **Signal** | Final success/failure | Rich environment feedback |
| **Exploration** | Random sampling | Reflective backtracking |
| **Learning** | Policy gradient on outcomes | SFT on experience corrections |
| **Capability** | Distribution sharpening | Agency expansion |
| **Metric** | Pass@1 | Pass@k (k >> 1) |

## Installation

```bash
# No external dependencies required for core framework
python leafe_framework.py
```

## Usage

### Basic Example

```python
from leafe_framework import LEAFEFramework, FeedbackSummarizer, ReflectiveExplorer, ExperienceDistiller

# Initialize components
summarizer = FeedbackSummarizer()
explorer = ReflectiveExplorer(summarizer)
distiller = ExperienceDistiller()

# Create LEAFE framework
leafe = LEAFEFramework(summarizer, explorer, distiller)

# Train
final_policy, metrics = leafe.train(
    tasks=your_tasks,
    environment=your_env,
    base_policy=your_policy,
    num_iterations=100
)
```

### Custom Environment

```python
class YourEnvironment:
    def reset(self, task):
        # Reset to initial state
        return initial_state
    
    def step(self, action):
        # Execute action
        # Return: (next_state, feedback, done, success)
        return next_state, feedback, done, success
```

### Custom Policy

```python
def your_policy(state):
    # Generate action from state
    return action
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        LEAFE Framework                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────────┐    ┌──────────────────┐                │
│  │   Base Policy   │───▶│  Generate Traj   │                │
│  └─────────────────┘    └────────┬─────────┘                │
│                                 │                          │
│                                 ▼                          │
│  ┌─────────────────────────────────────────────────────┐  │
│  │              Trajectory (Success/Failure)            │  │
│  └─────────────────────────────────────────────────────┘  │
│                                 │                          │
│                    ┌────────────┴────────────┐            │
│                    ▼                         ▼            │
│           ┌──────────────┐          ┌──────────────┐      │
│           │   Success    │          │   Failure    │      │
│           └──────────────┘          └──────┬─────┘      │
│                                              │            │
│                                              ▼            │
│  ┌─────────────────────────────────────────────────────┐  │
│  │              ReflectiveExplorer                      │  │
│  │  • Identify critical points                          │  │
│  │  • Backtrack to decision points                    │  │
│  │  • Explore alternatives with revised actions         │  │
│  └─────────────────────────────────────────────────────┘  │
│                                              │            │
│                                              ▼            │
│  ┌─────────────────────────────────────────────────────┐  │
│  │              FeedbackSummarizer                    │  │
│  │  • Extract actionable experience                     │  │
│  │  • Build context from trajectory                     │  │
│  │  • Generate corrections                              │  │
│  └─────────────────────────────────────────────────────┘  │
│                                              │            │
│                                              ▼            │
│  ┌─────────────────────────────────────────────────────┐  │
│  │              ExperienceDistiller                     │  │
│  │  • Collect experiences                               │  │
│  │  • Prepare SFT training data                         │  │
│  │  • Distill via supervised fine-tuning                │  │
│  └─────────────────────────────────────────────────────┘  │
│                                              │            │
│                                              ▼            │
│  ┌─────────────────────────────────────────────────────┐  │
│  │              Updated Policy                          │  │
│  └─────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Evaluation Metrics

### Pass@k
Probability that at least one of k attempts succeeds:

```python
pass_at_k = (number of tasks with ≥1 success in k attempts) / (total tasks)
```

LEAFE specifically optimizes for high k values (Pass@128), where outcome-driven methods struggle.

## Implementation Details

### Experience Format

```python
@dataclass
class Experience:
    context: str      # Situation description
    mistake: str      # What went wrong
    correction: str   # How to fix it
    confidence: float # Confidence score
```

### Training Data Format

```python
{
    'instruction': 'Given context and mistake, provide correction...',
    'input': '',
    'output': 'correction text',
    'metadata': {
        'source_decision': 3,
        'confidence': 0.9
    }
}
```

## Paper Reference

```bibtex
@article{ge2026leafe,
  title={Internalizing Agency from Reflective Experience},
  author={Ge, Rui and Fu, Yichao and Qian, Yuyang and Su, Junda and Zhao, Yiming and Zhao, Peng and Zhang, Hao},
  journal={arXiv preprint arXiv:2603.16843},
  year={2026}
}
```

## Related Work

- **GRPO**: Group Relative Policy Optimization (outcome-driven baseline)
- **Early Experience**: Experience-based method that LEAFE outperforms
- **RetroAgent**: Also uses reflective experience but different mechanism

## Author

Elsa (西安交通大学人工智能学院)

## License

MIT License
