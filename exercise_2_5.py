from typing import Optional
import numpy as np
import matplotlib.pyplot as plt


def exercise_2_5(
    number_of_experiments: int = 4000,
    initial_q_star: float = 1.0,
    number_of_steps: int = 1000,
    number_of_actions: int = 10,
    epsilon: float = 0.1,
    variance_random_walk: float = 0.01,
    variance_reward: float = 1.0,
    alpha: Optional[float] = None,
) -> np.ndarray:
    q_star_values = (
        np.ones(shape=(number_of_experiments, number_of_actions)) * initial_q_star
    )
    Q_approx_values = np.zeros(shape=(number_of_experiments, number_of_actions))
    accuracy_optimal_action = np.zeros(shape=(number_of_steps))
    for i in range(number_of_steps):
        selected_optimal_actions = 0
        if alpha is None:  # If alpha is not provided, we use the sample-average method.
            alpha = 1 / (i + 1)
        # First, we choose either 0 or 1 with probability epsilon
        choice = np.random.choice(
            [0, 1], size=number_of_experiments, p=[epsilon, 1 - epsilon]
        )
        # In case we obtain a zero, we perform a random action, otherwise, we perform a greedy action
        for j in range(number_of_experiments):
            if choice[j] == 0:
                # We take a random action
                action = np.random.choice(number_of_actions)
            else:
                # We take a greedy action
                action = int(np.argmax(Q_approx_values[j, :]))
            reward_obtained = np.random.normal(
                loc=q_star_values[j, action], scale=variance_reward
            )
            Q_approx_values[j, action] = Q_approx_values[j, action] + alpha * (
                reward_obtained - Q_approx_values[j, action]
            )
            optimal_action = np.argmax(q_star_values[j, :])
            if action == optimal_action:
                selected_optimal_actions += 1
            # After we perform the actions, we update the q_star_values performing a random walk.
            # We perform random walks to simulate non-stationary distributions.
            q_star_values[j, :] = q_star_values[j, :] + np.random.normal(
                loc=0, scale=variance_random_walk, size=number_of_actions
            )
        accuracy_optimal_action[i] = selected_optimal_actions / number_of_experiments
    return accuracy_optimal_action


if __name__ == "__main__":
    # Sample-average method
    accuracy_optimal_action_epsilon_0 = exercise_2_5(epsilon=0)
    accuracy_optimal_action_epsilon_0_1 = exercise_2_5(epsilon=0.1)
    accuracy_optimal_action_epsilon_0_01 = exercise_2_5(epsilon=0.01)
    plt.plot(accuracy_optimal_action_epsilon_0, label="epsilon=0")
    plt.plot(accuracy_optimal_action_epsilon_0_1, label="epsilon=0.1")
    plt.plot(accuracy_optimal_action_epsilon_0_01, label="epsilon=0.01")
    plt.legend()
    plt.show()
    # Fixed step-size method
    accuracy_optimal_action_epsilon_0 = exercise_2_5(epsilon=0, alpha=0.1)
    accuracy_optimal_action_epsilon_0_1 = exercise_2_5(epsilon=0.1, alpha=0.1)
    accuracy_optimal_action_epsilon_0_01 = exercise_2_5(epsilon=0.01, alpha=0.1)
    plt.plot(accuracy_optimal_action_epsilon_0, label="epsilon=0")
    plt.plot(accuracy_optimal_action_epsilon_0_1, label="epsilon=0.1")
    plt.plot(accuracy_optimal_action_epsilon_0_01, label="epsilon=0.01")
    plt.legend()
    plt.show()
