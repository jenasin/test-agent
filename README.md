# GridWorld RL Agent

Kompletní implementace reinforcement learning agenta pro řešení GridWorld prostředí pomocí **Deep Q-Network (DQN)** algoritmu. Projekt využívá knihovnu **Gymnasium** a **PyTorch** pro trénování agenta.

---

## 🎯 Cíle projektu

- ✅ Implementace Gymnasium-kompatibilního prostředí (GridWorld)
- ✅ Trénování DQN agenta s experience replay a target network
- ✅ Vizualizace trénovacího procesu a výsledků
- ✅ Evaluace natrénovaného agenta
- ✅ Analýza chování agenta

---

## 🏗️ Struktura projektu

```
test-agent/
├── environment/              # Prostředí pro RL
│   ├── __init__.py
│   └── gridworld_env.py     # GridWorld implementace s Gymnasium
├── agents/                  # RL agenti
│   ├── __init__.py
│   └── dqn_agent.py        # DQN implementace s neural network
├── results/                 # Výsledky tréninku a evaluace
│   ├── training/           # Modely a statistiky z tréninku
│   └── evaluation/         # Výsledky evaluace
├── run_training.py         # Script pro trénování
├── run_evaluation.py       # Script pro evaluaci
├── demo.py                 # Rychlá ukázka
├── requirements.txt        # Python závislosti
├── .gitignore
└── README.md
```

---

## 🚀 Rychlý start

### 1. Instalace závislostí

```bash
pip install -r requirements.txt
```

**Závislosti:**
- `gymnasium>=0.29.0` - RL prostředí API
- `torch>=2.0.0` - Neural network framework
- `numpy>=1.21.0` - Numerické operace
- `matplotlib>=3.4.0` - Vizualizace
- `tqdm>=4.65.0` - Progress bary

### 2. Rychlá ukázka

```bash
python demo.py
```

Ukázka rychle natrénuje agenta na 100 epizodách a zobrazí výsledky.

### 3. Plný trénink

```bash
python run_training.py --episodes 1000
```

### 4. Evaluace

```bash
python run_evaluation.py --episodes 100 --visualize
```

---

## 📊 GridWorld prostředí

### Popis

GridWorld je mřížkové prostředí, kde agent musí navigovat od startovní pozice k cíli, přičemž se musí vyhýbat překážkám.

### Specifikace

- **Observation Space**: `Box(29,)` - Flattened grid (5×5) + agent/goal positions
- **Action Space**: `Discrete(4)`
  - 0: Nahoru ↑
  - 1: Doprava →
  - 2: Dolů ↓
  - 3: Doleva ←
- **Počáteční stav**: Agent na pozici (0, 0)
- **Cíl**: Pozice (4, 4)
- **Překážky**: 3 náhodně umístěné překážky

### Systém odměn

| Událost | Odměna |
|---------|---------|
| Dosažení cíle | +100 |
| Naražení do překážky | -50 |
| Každý krok | -1 |

---

## 🤖 DQN Agent

### Architektura

**Deep Q-Network:**
```
Input (29) → Dense(128) → ReLU → Dense(128) → ReLU → Output(4)
```

### Klíčové vlastnosti

✅ **Experience Replay Buffer** (10,000 transitions)
- Ukládání přechodů (s, a, r, s', done)
- Sampling náhodných batch pro trénování
- Lepší využití dat a stabilita

✅ **Target Network**
- Oddělená síť pro výpočet target Q-values
- Periodická aktualizace (každých 10 kroků)
- Stabilnější trénování

✅ **Epsilon-Greedy Exploration**
- Vyvážení explorace vs. exploitace
- Postupné snižování epsilon (decay)

### Hyperparametry

| Parametr | Hodnota | Popis |
|----------|---------|-------|
| Learning rate | 0.001 | Rychlost učení |
| Gamma (γ) | 0.99 | Discount faktor |
| Epsilon start | 1.0 | Počáteční explorace |
| Epsilon end | 0.01 | Minimální explorace |
| Epsilon decay | 0.995 | Rychlost snižování |
| Batch size | 64 | Velikost mini-batch |
| Buffer size | 10,000 | Velikost replay bufferu |
| Target update | 10 | Frekvence aktualizace target net |

---

## 📝 Použití

### Trénování

```bash
# Základní trénink (1000 epizod)
python run_training.py

# Vlastní konfigurace
python run_training.py --episodes 2000 --grid-size 7 --obstacles 5 --lr 0.0005 --name experiment_1

# Argumenty:
#   --episodes      Počet trénovacích epizod (default: 1000)
#   --grid-size     Velikost gridu (default: 5)
#   --obstacles     Počet překážek (default: 3)
#   --lr            Learning rate (default: 0.001)
#   --gamma         Discount faktor (default: 0.99)
#   --batch-size    Batch size (default: 64)
#   --name          Název běhu (default: auto timestamp)
```

**Výstup tréninku:**
```
🎮 TRAINING DQN AGENT IN GRIDWORLD
Run name: dqn_20250130_143052
Grid size: 5x5
Obstacles: 3
Episodes: 1000
Results directory: results/training/dqn_20250130_143052

Training Progress: 100%|████████| 1000/1000
Episode 50/1000 | Avg Reward: -12.34 | Avg Length: 45.2 | Success Rate: 32.00% | Epsilon: 0.779
Episode 100/1000 | Avg Reward: 23.45 | Avg Length: 32.1 | Success Rate: 68.00% | Epsilon: 0.606
...
```

**Vygenerované soubory:**
- `model_final.pt` - Natrénovaný model
- `model_episode_*.pt` - Checkpointy během tréninku
- `training_stats.json` - Statistiky tréninku
- `training_progress.png` - Grafy tréninku

### Evaluace

```bash
# Evaluovat poslední natrénovaný model
python run_evaluation.py

# Evaluovat konkrétní model
python run_evaluation.py --model results/training/dqn_20250130_143052/model_final.pt

# S vizualizací
python run_evaluation.py --episodes 50 --visualize

# Argumenty:
#   --model       Cesta k modelu (default: poslední)
#   --episodes    Počet evaluačních epizod (default: 100)
#   --render      Zobrazit epizody v reálném čase
#   --visualize   Vygenerovat vizualizaci trajektorie
```

**Výstup evaluace:**
```
🎯 EVALUATING DQN AGENT
Using latest model: results/training/dqn_20250130_143052/model_final.pt

Training Configuration:
  Grid size: 5
  Obstacles: 3
  Episodes trained: 1000

📊 EVALUATION RESULTS
Total Episodes: 100
Average Reward: 89.45 ± 12.34
Average Steps: 8.2 ± 2.1
Success Rate: 94.00%
Best Episode Reward: 99.00
Worst Episode Reward: -15.00
```

**Vygenerované vizualizace:**
- `evaluation_results.png` - Grafy výsledků (rewards, steps, success, actions)
- `reward_distribution.png` - Histogram odměn
- `episode_trajectory.png` - Vizualizace trajektorie agenta

---

## 📈 Výsledky a metriky

### Trénovací metriky

1. **Episode Rewards** - Celková odměna za epizodu
2. **Episode Lengths** - Počet kroků k dokončení
3. **Success Rate** - Procento úspěšných epizod (dosažení cíle)
4. **Training Loss** - MSE loss z DQN update

### Evaluační metriky

1. **Average Reward** - Průměrná odměna přes všechny epizody
2. **Success Rate** - Úspěšnost bez explorace
3. **Action Distribution** - Rozložení použitých akcí
4. **Trajectory Visualization** - Cesta agenta v prostředí

---

## 🎓 Teoretické koncepty

### Q-Learning

Q-learning je off-policy TD algoritmus, který se učí akční-hodnotovou funkci Q(s,a):

```
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
                              a'
```

### Deep Q-Network (DQN)

DQN aproximuje Q-funkci pomocí neuronové sítě a využívá:

1. **Experience Replay**: Ukládání přechodů a learning z náhodných batchů
2. **Target Network**: Oddělená síť pro stabilní target hodnoty
3. **Epsilon-Greedy**: Vyvážení explorace a exploitace

### Problémy a řešení

| Problém | Řešení |
|---------|---------|
| Nestabilní učení | Target network + experience replay |
| Korelovaná data | Random sampling z replay bufferu |
| Exploration vs. exploitation | Epsilon-greedy s decay |
| Overestimation | Target network |

---

## 🔧 Rozšíření projektu

### Možná vylepšení

1. **Double DQN** - Snížení overestimation bias
2. **Dueling DQN** - Oddělení value a advantage funkcí
3. **Prioritized Experience Replay** - Důležitější transitions častěji
4. **Různá prostředí** - Větší grid, více překážek, moving obstacles
5. **Multi-agent** - Více agentů v prostředí

### Příklad modifikace prostředí

```python
# environment/gridworld_env.py
# Přidat moving obstacles:

class GridWorldEnv(gym.Env):
    def step(self, action):
        # ... existing code ...

        # Move obstacles randomly
        for i, obs in enumerate(self.obstacles):
            direction = self.np_random.integers(0, 4)
            new_obs = obs.copy()
            if direction == 0:
                new_obs[0] = max(0, new_obs[0] - 1)
            # ... other directions
            self.obstacles[i] = new_obs
```

---

## 🐛 Troubleshooting

### Časté problémy

**1. Agent se nenaučí:**
- Zvyš počet epizod (`--episodes 2000`)
- Zkus nižší learning rate (`--lr 0.0005`)
- Zkontroluj, že agent exploruje (epsilon > 0)

**2. Nízká success rate:**
- Prostředí může být příliš složité
- Zmenši grid nebo sniž počet překážek
- Trénuj déle

**3. Memory error:**
- Zmenši batch size (`--batch-size 32`)
- Zmenši replay buffer v `agents/dqn_agent.py`

**4. Pomalé trénování:**
- Pokud máš GPU, PyTorch ho automaticky použije
- Zmenši neural network (upravit v `agents/dqn_agent.py`)

---

## 📚 Reference

- [Playing Atari with Deep Reinforcement Learning (Mnih et al., 2013)](https://arxiv.org/abs/1312.5602)
- [Human-level control through deep reinforcement learning (Mnih et al., 2015)](https://www.nature.com/articles/nature14236)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

## 📄 Licence

MIT License

---

## 🎉 Závěr

Tento projekt demonstruje:
- ✅ Implementaci vlastního Gymnasium prostředí
- ✅ Trénování DQN agenta s moderními technikami
- ✅ Vizualizaci a evaluaci výsledků
- ✅ Čistou strukturu kódu
