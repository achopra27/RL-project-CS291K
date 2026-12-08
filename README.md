# PlaneImitation
CMPSC291K - Introduction to Robot Learning Final Project

## RL Pipeline
1. Train with dagger `python -m rl.train dagger`
2. Finetune with PPO `python -m rl.train ppo`
3. Evaluate `python -m rl.evaluate --checkpoint <pytorch model>`