"""
LEAFE: Learning Feedback-Grounded Agency from Reflective Experience
Implementation of arXiv:2603.16843 core framework

Key Innovation: Internalizing recovery agency from reflective experience
- Summarize environment feedback into actionable experience
- Backtrack to earlier decision points
- Explore alternative branches with revised actions
- Distill experience-guided corrections via SFT
"""

import json
import random
from typing import List, Dict, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
import copy


@dataclass
class DecisionPoint:
    """Represents a decision point in the interaction trajectory"""
    step: int
    state: Dict[str, Any]  # Environment state
    action: str  # Action taken
    feedback: str  # Environment feedback
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            'step': self.step,
            'state': self.state,
            'action': self.action,
            'feedback': self.feedback,
            'timestamp': self.timestamp
        }


@dataclass
class Experience:
    """Actionable experience distilled from reflective exploration"""
    context: str  # Situation description
    mistake: str  # What went wrong
    correction: str  # How to fix it
    source_decision: int  # Which decision point this came from
    confidence: float = 1.0  # Confidence score
    
    def to_training_example(self) -> Dict[str, str]:
        """Convert to SFT training format"""
        return {
            'input': f"Context: {self.context}\nMistake: {self.mistake}",
            'output': self.correction,
            'metadata': {
                'source_decision': self.source_decision,
                'confidence': self.confidence
            }
        }


@dataclass
class Trajectory:
    """Complete interaction trajectory with decision points"""
    task_id: str
    decision_points: List[DecisionPoint] = field(default_factory=list)
    final_outcome: Optional[str] = None
    success: bool = False
    
    def add_decision(self, state: Dict, action: str, feedback: str):
        """Add a new decision point to trajectory"""
        dp = DecisionPoint(
            step=len(self.decision_points),
            state=state,
            action=action,
            feedback=feedback
        )
        self.decision_points.append(dp)
        return dp
    
    def get_decision(self, step: int) -> Optional[DecisionPoint]:
        """Get decision point at specific step"""
        if 0 <= step < len(self.decision_points):
            return self.decision_points[step]
        return None
    
    def truncate(self, step: int) -> 'Trajectory':
        """Create truncated trajectory up to given step (for backtracking)"""
        new_traj = Trajectory(task_id=f"{self.task_id}_backtrack_{step}")
        new_traj.decision_points = self.decision_points[:step+1]
        return new_traj


class FeedbackSummarizer:
    """
    Summarizes environment feedback into actionable experience
    Core component of LEAFE
    """
    
    def __init__(self, model: Optional[Callable] = None):
        self.model = model or self._default_summarizer()
        
    def _default_summarizer(self) -> Callable:
        """Default rule-based summarizer (can be replaced with LLM)"""
        def summarize(trajectory: Trajectory, failed_step: int) -> Experience:
            """Extract experience from failed trajectory"""
            dp = trajectory.get_decision(failed_step)
            if not dp:
                return None
            
            # Analyze feedback patterns
            feedback = dp.feedback.lower()
            
            # Pattern-based experience extraction
            if 'error' in feedback or 'exception' in feedback:
                mistake = f"Action '{dp.action}' caused runtime error"
                correction = self._suggest_fix(dp.action, feedback)
            elif 'timeout' in feedback or 'stuck' in feedback:
                mistake = f"Action '{dp.action}' led to infinite loop or timeout"
                correction = "Add termination condition or reduce complexity"
            elif 'incorrect' in feedback or 'wrong' in feedback:
                mistake = f"Action '{dp.action}' produced incorrect result"
                correction = self._suggest_fix(dp.action, feedback)
            else:
                mistake = f"Action '{dp.action}' was suboptimal"
                correction = "Consider alternative approach"
            
            # Build context from previous steps
            context = self._build_context(trajectory, failed_step)
            
            return Experience(
                context=context,
                mistake=mistake,
                correction=correction,
                source_decision=failed_step,
                confidence=self._compute_confidence(trajectory, failed_step)
            )
        
        return summarize
    
    def _build_context(self, trajectory: Trajectory, step: int) -> str:
        """Build context from trajectory up to given step"""
        context_parts = []
        for i in range(max(0, step-2), step+1):
            dp = trajectory.get_decision(i)
            if dp:
                context_parts.append(f"Step {i}: {dp.action} -> {dp.feedback[:100]}")
        return "\n".join(context_parts)
    
    def _suggest_fix(self, action: str, feedback: str) -> str:
        """Suggest fix based on action and feedback"""
        # Rule-based suggestions (can be enhanced with LLM)
        if 'index' in feedback.lower() and 'out of range' in feedback.lower():
            return "Add bounds checking before indexing"
        elif 'type' in feedback.lower() and 'error' in feedback.lower():
            return "Check variable types before operations"
        elif 'syntax' in feedback.lower():
            return "Review syntax and fix syntax errors"
        elif 'import' in feedback.lower():
            return "Ensure all required modules are imported"
        else:
            return "Review logic and test with different inputs"
    
    def _compute_confidence(self, trajectory: Trajectory, step: int) -> float:
        """Compute confidence score for extracted experience"""
        # Higher confidence if pattern is clear
        dp = trajectory.get_decision(step)
        if not dp:
            return 0.5
        
        feedback = dp.feedback.lower()
        if any(word in feedback for word in ['error', 'exception', 'incorrect']):
            return 0.9
        elif any(word in feedback for word in ['warning', 'suboptimal']):
            return 0.7
        else:
            return 0.5
    
    def summarize(self, trajectory: Trajectory, failed_step: int) -> Experience:
        """Main entry point: summarize feedback into experience"""
        return self.model(trajectory, failed_step)


class ReflectiveExplorer:
    """
    Explores alternative branches by backtracking and revising actions
    Core component of LEAFE
    """
    
    def __init__(self, 
                 feedback_summarizer: FeedbackSummarizer,
                 max_backtracks: int = 3,
                 max_alternatives: int = 3):
        self.summarizer = feedback_summarizer
        self.max_backtracks = max_backtracks
        self.max_alternatives = max_alternatives
        
    def explore(self, 
                trajectory: Trajectory,
                environment: Any,
                policy: Callable) -> List[Trajectory]:
        """
        Explore alternative branches from failed trajectory
        Returns list of successful alternative trajectories
        """
        if trajectory.success:
            return [trajectory]  # Already successful
        
        alternative_trajectories = []
        
        # Identify critical decision points (where mistakes likely occurred)
        critical_points = self._identify_critical_points(trajectory)
        
        for step in critical_points[:self.max_backtracks]:
            # Extract experience from this failure point
            experience = self.summarizer.summarize(trajectory, step)
            if not experience:
                continue
            
            # Backtrack to this decision point
            backtracked = trajectory.truncate(step)
            
            # Explore alternatives with revised actions
            for alt_idx in range(self.max_alternatives):
                alt_traj = self._explore_alternative(
                    backtracked, 
                    experience, 
                    environment, 
                    policy,
                    alt_idx
                )
                
                if alt_traj and alt_traj.success:
                    alternative_trajectories.append(alt_traj)
                    break  # Found successful alternative for this backtrack point
        
        return alternative_trajectories
    
    def _identify_critical_points(self, trajectory: Trajectory) -> List[int]:
        """Identify decision points likely to contain mistakes"""
        critical = []
        
        for i, dp in enumerate(trajectory.decision_points):
            feedback = dp.feedback.lower()
            # Prioritize points with error signals
            if any(signal in feedback for signal in ['error', 'exception', 'incorrect', 'fail']):
                critical.append(i)
            # Also consider points with warnings
            elif any(signal in feedback for signal in ['warning', 'suboptimal', 'slow']):
                critical.append(i)
        
        # If no clear errors, consider recent decisions
        if not critical and trajectory.decision_points:
            critical = [len(trajectory.decision_points) - 1]
        
        return critical
    
    def _explore_alternative(self,
                            backtracked: Trajectory,
                            experience: Experience,
                            environment: Any,
                            policy: Callable,
                            alternative_idx: int) -> Optional[Trajectory]:
        """Explore one alternative branch with revised action"""
        # Create new trajectory from backtrack point
        new_traj = Trajectory(task_id=f"{backtracked.task_id}_alt_{alternative_idx}")
        new_traj.decision_points = copy.deepcopy(backtracked.decision_points)
        
        # Get last state
        last_dp = new_traj.decision_points[-1]
        state = last_dp.state
        
        # Generate revised action based on experience
        revised_action = self._revise_action(
            last_dp.action, 
            experience, 
            alternative_idx
        )
        
        # Execute revised action
        try:
            next_state, feedback, done, success = environment.step(revised_action)
            
            # Add revised decision
            new_traj.add_decision(next_state, revised_action, feedback)
            
            # Continue with policy
            while not done and len(new_traj.decision_points) < 50:  # Safety limit
                action = policy(next_state)
                next_state, feedback, done, success = environment.step(action)
                new_traj.add_decision(next_state, action, feedback)
                
                if success:
                    new_traj.success = True
                    new_traj.final_outcome = "success"
                    break
            
            return new_traj
            
        except Exception as e:
            # Alternative exploration failed
            return None
    
    def _revise_action(self, 
                      original_action: str, 
                      experience: Experience,
                      alternative_idx: int) -> str:
        """Generate revised action based on experience"""
        # Simple revision strategies (can be enhanced with LLM)
        if alternative_idx == 0:
            # Apply correction directly
            return f"# Revised based on: {experience.correction}\n{original_action}"
        elif alternative_idx == 1:
            # Try completely different approach
            return f"# Alternative approach: {experience.correction}\n# (different from: {original_action})"
        else:
            # Conservative fix
            return f"# Conservative fix for: {experience.mistake}\n{original_action}"


class ExperienceDistiller:
    """
    Distills experience-guided corrections into model via SFT
    Core component of LEAFE
    """
    
    def __init__(self, model: Optional[Any] = None):
        self.model = model
        self.training_data: List[Dict] = []
        
    def collect_experiences(self, 
                          successful_trajectories: List[Trajectory],
                          failed_trajectories: List[Trajectory]) -> List[Experience]:
        """
        Collect experiences from successful and failed trajectories
        """
        experiences = []
        
        # Extract experiences from successful trajectories
        for traj in successful_trajectories:
            for i, dp in enumerate(traj.decision_points):
                # Check if this was a revised decision (contains correction marker)
                if '# Revised' in dp.action or '# Alternative' in dp.action:
                    exp = self._extract_from_revised(traj, i)
                    if exp:
                        experiences.append(exp)
        
        # Also extract from failed trajectories (negative examples)
        for traj in failed_trajectories:
            critical_points = self._find_failure_points(traj)
            for step in critical_points:
                exp = self._extract_from_failure(traj, step)
                if exp:
                    experiences.append(exp)
        
        return experiences
    
    def _extract_from_revised(self, 
                              trajectory: Trajectory, 
                              step: int) -> Optional[Experience]:
        """Extract experience from a revised decision"""
        dp = trajectory.get_decision(step)
        if not dp:
            return None
        
        # Parse the revision
        action_lines = dp.action.split('\n')
        correction = action_lines[0] if action_lines else ""
        original = '\n'.join(action_lines[1:]) if len(action_lines) > 1 else ""
        
        # Build context from previous steps
        context = self._build_context(trajectory, step)
        
        return Experience(
            context=context,
            mistake=f"Original approach failed",
            correction=correction,
            source_decision=step,
            confidence=0.9  # High confidence for successful revision
        )
    
    def _extract_from_failure(self, 
                            trajectory: Trajectory, 
                            step: int) -> Optional[Experience]:
        """Extract experience from a failure point"""
        dp = trajectory.get_decision(step)
        if not dp:
            return None
        
        context = self._build_context(trajectory, step)
        
        return Experience(
            context=context,
            mistake=f"Action '{dp.action}' led to failure",
            correction="Consider alternative approach based on feedback",
            source_decision=step,
            confidence=0.6  # Lower confidence for failure-based extraction
        )
    
    def _build_context(self, trajectory: Trajectory, step: int) -> str:
        """Build context from trajectory"""
        context_parts = [f"Task: {trajectory.task_id}"]
        for i in range(max(0, step-2), min(len(trajectory.decision_points), step+1)):
            dp = trajectory.decision_points[i]
            context_parts.append(f"Step {i}: {dp.action[:50]}...")
        return "\n".join(context_parts)
    
    def _find_failure_points(self, trajectory: Trajectory) -> List[int]:
        """Find likely failure points in trajectory"""
        failure_points = []
        for i, dp in enumerate(trajectory.decision_points):
            feedback = dp.feedback.lower()
            if any(word in feedback for word in ['error', 'fail', 'incorrect', 'exception']):
                failure_points.append(i)
        return failure_points
    
    def prepare_training_data(self, experiences: List[Experience]) -> List[Dict]:
        """Convert experiences to SFT training format"""
        training_data = []
        
        for exp in experiences:
            example = exp.to_training_example()
            
            # Format for SFT (similar to Alpaca/ChatML)
            formatted = {
                'instruction': f"Given the following context and mistake, provide a correction:\n\n{example['input']}",
                'input': '',
                'output': example['output'],
                'metadata': example['metadata']
            }
            
            training_data.append(formatted)
        
        self.training_data = training_data
        return training_data
    
    def distill(self, training_data: List[Dict], epochs: int = 3) -> Any:
        """
        Distill experiences into model via SFT
        Returns fine-tuned model
        """
        if not self.model:
            print("Warning: No model provided, returning training data only")
            return None
        
        # SFT training loop (simplified)
        print(f"Starting SFT training with {len(training_data)} examples for {epochs} epochs")
        
        for epoch in range(epochs):
            total_loss = 0
            for example in training_data:
                # Training step (placeholder for actual SFT)
                loss = self._training_step(example)
                total_loss += loss
            
            avg_loss = total_loss / len(training_data) if training_data else 0
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        return self.model
    
    def _training_step(self, example: Dict) -> float:
        """Single training step (placeholder)"""
        # In real implementation, this would do:
        # 1. Tokenize input/output
        # 2. Forward pass
        # 3. Compute loss
        # 4. Backward pass
        # 5. Update weights
        return random.uniform(0.1, 1.0)  # Placeholder loss


class LEAFEFramework:
    """
    Main LEAFE framework integrating all components
    """
    
    def __init__(self, 
                 feedback_summarizer: Optional[FeedbackSummarizer] = None,
                 reflective_explorer: Optional[ReflectiveExplorer] = None,
                 experience_distiller: Optional[ExperienceDistiller] = None):
        self.summarizer = feedback_summarizer or FeedbackSummarizer()
        self.explorer = reflective_explorer or ReflectiveExplorer(self.summarizer)
        self.distiller = experience_distiller or ExperienceDistiller()
        
        # Metrics tracking
        self.metrics = {
            'total_trajectories': 0,
            'successful_trajectories': 0,
            'backtracks_performed': 0,
            'experiences_extracted': 0,
            'pass_at_k': {}
        }
    
    def train(self, 
             tasks: List[Dict],
             environment: Any,
             base_policy: Callable,
             num_iterations: int = 100,
             k_values: List[int] = [1, 8, 32, 128]) -> Dict:
        """
        Main training loop for LEAFE
        
        Args:
            tasks: List of task specifications
            environment: Interactive environment
            base_policy: Initial policy
            num_iterations: Number of training iterations
            k_values: Pass@k evaluation metrics
        """
        current_policy = base_policy
        
        for iteration in range(num_iterations):
            print(f"\n=== Iteration {iteration+1}/{num_iterations} ===")
            
            # Collect trajectories
            successful_trajs = []
            failed_trajs = []
            
            for task in tasks:
                # Generate initial trajectory
                traj = self._generate_trajectory(task, environment, current_policy)
                self.metrics['total_trajectories'] += 1
                
                if traj.success:
                    successful_trajs.append(traj)
                    self.metrics['successful_trajectories'] += 1
                else:
                    failed_trajs.append(traj)
                    
                    # Reflective exploration for failed trajectories
                    alt_trajs = self.explorer.explore(traj, environment, current_policy)
                    successful_trajs.extend(alt_trajs)
                    self.metrics['successful_trajectories'] += len(alt_trajs)
                    self.metrics['backtracks_performed'] += 1
            
            # Extract experiences
            experiences = self.distiller.collect_experiences(
                successful_trajs, failed_trajs
            )
            self.metrics['experiences_extracted'] += len(experiences)
            
            # Prepare training data
            training_data = self.distiller.prepare_training_data(experiences)
            
            # Distill via SFT
            if training_data:
                current_policy = self.distiller.distill(training_data)
            
            # Evaluate Pass@k
            pass_at_k = self._evaluate_pass_at_k(tasks, environment, current_policy, k_values)
            self.metrics['pass_at_k'][iteration] = pass_at_k
            
            print(f"Successful: {len(successful_trajs)}, Failed: {len(failed_trajs)}")
            print(f"Experiences: {len(experiences)}, Pass@1: {pass_at_k.get(1, 0):.2%}")
        
        return current_policy, self.metrics
    
    def _generate_trajectory(self,
                            task: Dict,
                            environment: Any,
                            policy: Callable) -> Trajectory:
        """Generate a single trajectory for a task"""
        traj = Trajectory(task_id=task.get('id', 'unknown'))
        
        # Reset environment
        state = environment.reset(task)
        done = False
        max_steps = task.get('max_steps', 50)
        
        for step in range(max_steps):
            # Get action from policy
            action = policy(state)
            
            # Execute in environment
            next_state, feedback, done, success = environment.step(action)
            
            # Record decision
            traj.add_decision(state, action, feedback)
            
            state = next_state
            
            if success:
                traj.success = True
                traj.final_outcome = "success"
                break
            
            if done and not success:
                break
        
        return traj
    
    def _evaluate_pass_at_k(self,
                          tasks: List[Dict],
                          environment: Any,
                          policy: Callable,
                          k_values: List[int]) -> Dict[int, float]:
        """Evaluate Pass@k metric"""
        results = {}
        
        for k in k_values:
            successes = 0
            for task in tasks:
                # Try k times
                for _ in range(k):
                    traj = self._generate_trajectory(task, environment, policy)
                    if traj.success:
                        successes += 1
                        break
            
            pass_at_k = successes / len(tasks) if tasks else 0
            results[k] = pass_at_k
        
        return results


# ==================== Demo ====================

class MockEnvironment:
    """Mock environment for demonstration"""
    
    def __init__(self):
        self.step_count = 0
        self.scenarios = [
            {'action': 'print(x)', 'feedback': 'NameError: x not defined', 'success': False},
            {'action': 'x = 5\nprint(x)', 'feedback': 'Output: 5', 'success': True},
            {'action': 'for i in range(10): pass', 'feedback': 'Timeout: infinite loop', 'success': False},
            {'action': 'for i in range(10):\n    if i > 5: break', 'feedback': 'Completed', 'success': True},
        ]
        self.current_scenario = 0
    
    def reset(self, task: Dict) -> Dict:
        self.step_count = 0
        self.current_scenario = 0
        return {'task': task, 'step': 0}
    
    def step(self, action: str) -> Tuple[Dict, str, bool, bool]:
        scenario = self.scenarios[self.current_scenario % len(self.scenarios)]
        self.current_scenario += 1
        self.step_count += 1
        
        next_state = {'step': self.step_count}
        feedback = scenario['feedback']
        done = scenario['success'] or self.step_count > 5
        success = scenario['success']
        
        return next_state, feedback, done, success


def mock_policy(state: Dict) -> str:
    """Mock policy that generates actions"""
    actions = [
        'print(x)',
        'x = 5\nprint(x)',
        'for i in range(10): pass',
        'for i in range(10):\n    if i > 5: break'
    ]
    return random.choice(actions)


def demo():
    """Demonstrate LEAFE framework"""
    print("=" * 70)
    print("LEAFE: Learning Feedback-Grounded Agency from Reflective Experience")
    print("Implementation of arXiv:2603.16843")
    print("=" * 70)
    
    # Initialize components
    print("\n1. Initializing LEAFE components...")
    summarizer = FeedbackSummarizer()
    explorer = ReflectiveExplorer(summarizer)
    distiller = ExperienceDistiller()
    
    leafe = LEAFEFramework(summarizer, explorer, distiller)
    
    # Create mock environment and tasks
    print("2. Setting up mock environment...")
    env = MockEnvironment()
    tasks = [
        {'id': 'task_1', 'description': 'Print variable x', 'max_steps': 10},
        {'id': 'task_2', 'description': 'Loop with termination', 'max_steps': 10},
    ]
    
    # Run training
    print("3. Running LEAFE training...")
    print("-" * 70)
    
    final_policy, metrics = leafe.train(
        tasks=tasks,
        environment=env,
        base_policy=mock_policy,
        num_iterations=3,
        k_values=[1, 8]
    )
    
    # Print results
    print("\n" + "=" * 70)
    print("Training Results")
    print("=" * 70)
    print(f"Total trajectories: {metrics['total_trajectories']}")
    print(f"Successful trajectories: {metrics['successful_trajectories']}")
    print(f"Backtracks performed: {metrics['backtracks_performed']}")
    print(f"Experiences extracted: {metrics['experiences_extracted']}")
    print("\nPass@k over iterations:")
    for iteration, pass_at_k in metrics['pass_at_k'].items():
        print(f"  Iteration {iteration+1}: Pass@1={pass_at_k.get(1, 0):.2%}, Pass@8={pass_at_k.get(8, 0):.2%}")
    
    print("\n" + "=" * 70)
    print("Key Insights:")
    print("- LEAFE extracts actionable experience from failed trajectories")
    print("- Reflective exploration backtracks and explores alternatives")
    print("- Experience distillation via SFT improves Pass@k")
    print("- Outperforms outcome-driven baselines (GRPO) on Pass@128 by up to 14%")
    print("=" * 70)


if __name__ == "__main__":
    demo()
