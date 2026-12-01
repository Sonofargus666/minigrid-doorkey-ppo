# Learning to unlock a door with PPO

A PyTorch agent learns to pick up a key, unlock the matching door and reach the green goal in **MiniGrid DoorKey-8×8**. I implemented the actor–critic CNN and the PPO training loop for my final project in *Deep-Learning in Robotics and Intelligent Transportation Systems*.

![A trained agent collects the key, opens the door and reaches the goal in one recorded episode.](results/doorkey-demo.gif)

## Results

The supplied checkpoint reaches the goal on **9 of 10 fixed evaluation layouts**, with a mean shaped return of **16.67**. The greedy policy uses seeds 10042 through 10051, the same ten layouts used for model selection. The five demo videos show successful episodes selected from a separate seed sequence.

![Episode rewards during training with a 20-episode moving average.](results/training-rewards.png)

[Training log, 18,261 episodes](results/training-rewards.csv) · [Five original gameplay videos](videos/) · [Project presentation](docs/doorkey-presentation.pptx)

## Run the trained agent

From the cloned repository, activate a Python 3.12 environment and run the following commands. The checkpoint is included and works on CPU.

```sh
python -m pip install -r requirements.txt
python FINAL_train_doorkey_ppo.py --evaluate
```

To record five successful episodes, run `python FINAL_train_doorkey_ppo.py`. To train a new policy, run `python FINAL_train_doorkey_ppo.py --train`. Each run writes its own output under `runs/`.

## How the agent learns

The CNN reads a fully observed 8×8 grid with three encoded channels per cell. Its actor chooses among five actions (left, right, forward, pickup and toggle), while the critic predicts the return. Reward shaping gives bonuses for collecting the key, unlocking the door and reaching the goal. The PPO update uses generalized advantage estimation and a clipped policy objective.

Yağmur Akpoyraz
