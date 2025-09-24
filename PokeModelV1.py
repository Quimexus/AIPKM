import random
import time
import json
import hashlib
import os
from pyboy import PyBoy
import imagehash
import keyboard

SIZE = 10
ACTIONS = ["a","b","up","down","left","right", "wait"]
Q_FILE = "q_table.json"
IMAGE_FILE = "imagedata.json"
pyboy = PyBoy('PokemonBlue.gb', sound_emulated=False)
pyboy.set_emulation_speed(0)

total_pkm_level = 6
faint_exp_lose = False
enemy_exp_gained = False
areas_visited = []

image_data = []
with open(IMAGE_FILE, "w") as f:
    json.dump([], f)
#if os.path.exists(IMAGE_FILE):
    #with open(IMAGE_FILE, "r") as f:
        #image_data = json.load(f)
#else:
    #image_data = []

if os.path.exists(Q_FILE):
    with open(Q_FILE, "r") as q:
        Q = json.load(q)
else:
    Q = {}


def screenshotFunc():
    img = pyboy.screen.image.convert("L")
    return imagehash.phash(img)

def clear_data():
    global Q
    Q = {}
    image_data = []
    with open(Q_FILE, "w") as f:
        json.dump({}, f)
    with open(IMAGE_FILE, "w") as f:
        json.dump([], f)

def step(state, action):
    enemy_last_hp = pyboy.memory[0xCFE6] + pyboy.memory[0xCFE7]
    if action in ACTIONS and action != "wait":
        pyboy.button_press(action)
        for _ in range(16):
            pyboy.tick()
        pyboy.button_release(action)
    else:
        for _ in range(16):
            pyboy.tick()
    party_hp = pyboy.memory[0xD16C] + pyboy.memory[0xD16D] + pyboy.memory[0xD198] + pyboy.memory[0xD199] + pyboy.memory[0xD1C4] + pyboy.memory[0xD1C5] + pyboy.memory[0xD1F0] + pyboy.memory[0xD1F1] + pyboy.memory[0xD21C] + pyboy.memory[0xD21D] + pyboy.memory[0xD248] + pyboy.memory[0xD249]
    party_lvl = pyboy.memory[0xD18C] + pyboy.memory[0xD1B8] + pyboy.memory[0xD1E4] + pyboy.memory[0xD210] + pyboy.memory[0xD23C] + pyboy.memory[0xD268]
    enemy_hp = pyboy.memory[0xCFE6] + pyboy.memory[0xCFE7]
    enemy_max_hp = pyboy.memory[0xCFF4] + pyboy.memory[0xCFF5]
    global total_pkm_level
    global faint_exp_lose
    global enemy_exp_gained
    global reward
    reward = -0.005
    new_state = screenshotFunc()

    #exploration
    if pyboy.memory[0xD057] == 0:
        for old in image_data:
            if new_state - (imagehash.hex_to_hash(old) if isinstance(old, str) else old) < 18: #lower, more img
                break
        else:
            reward = 0.3
            image_data.append(new_state)
            print(f"pressed {action} and got {reward} with new table length of {len(image_data)}")

    #new map area
    if not pyboy.memory[0xD35E] in areas_visited:
        areas_visited.append(pyboy.memory[0xD35E])
        reward += 1
        print(f"new map area! gained 5 points")


    #if damaged enemy pkm or stalling
    if enemy_hp != enemy_last_hp and enemy_hp != enemy_max_hp and pyboy.memory[0xD057] != 0:
        enemy_last_hp = enemy_hp
        reward += 0.2
        print(f"damaged enemy! got 0.5 points")
    elif pyboy.memory[0xD057] != 0:
        reward -= 0.05
        #print(f"stalling in battle! lost 0.05 points")

    #if defeated enemy pkm
    if enemy_hp == 0 and enemy_max_hp > 0 and enemy_exp_gained == False:
        reward += 0.5
        print(f"defeated enemy! got 1 point")
        enemy_exp_gained = True
        print((pyboy.memory[0xCFF4]) + pyboy.memory[0xCFF5])
        print(pyboy.memory[0xCCD5])
    elif enemy_hp != 0:
        enemy_exp_gained = False

    #if level up
    if party_lvl != total_pkm_level:
        reward += total_pkm_level
        total_pkm_level = party_lvl
        print(f"new party level! got {party_lvl} points")

    #fainting
    if party_hp == 0 and party_lvl > 5 and faint_exp_lose == False:
        print(party_lvl)
        reward -= 0.5
        faint_exp_lose = True
        print(f"party fainted! lost 1 point")
    elif party_hp != 0:
        faint_exp_lose = False

    return new_state, reward



alpha = 0.1
gamma = 0.9
epsilon = 0.3
episodes = 200000000000
image_data.append(screenshotFunc())
recentState = screenshotFunc()


if keyboard.is_pressed('c'):
    clear_data()

for ep in range(episodes):
    if keyboard.is_pressed('s') and keyboard.is_pressed('1'):
        with open("state_file.state", "wb") as f:
            print("saved")
            pyboy.save_state(f)
    if keyboard.is_pressed('c') and keyboard.is_pressed('1'):
        print("cleared Q data")
        clear_data()
    if keyboard.is_pressed('l') and keyboard.is_pressed('1'):
        if os.path.getsize("state_file.state") > 0:
            with open("state_file.state", "rb") as f:
                pyboy.load_state(f)
    if keyboard.is_pressed('v') and keyboard.is_pressed('1'):
        print("model data updated.")
        with open(Q_FILE, "w") as f:
            json.dump({str(k): v for k, v in Q.items()}, f)
        with open(IMAGE_FILE, "w") as f:
           json.dump([str(h) for h in image_data], f)

    state = str(screenshotFunc())
    if state not in Q:
        Q[state] = {a: 0 for a in ACTIONS}
    if random.random() < epsilon:
        action = random.choice(ACTIONS)
    else:
        action = max(Q[state], key=Q[state].get)

    next_state, reward = step(state, action)
    if next_state not in Q:
        Q[next_state] = {a: 0 for a in ACTIONS}

    best_next = max(Q[next_state].values())
    Q[state][action] += alpha * (reward + gamma * best_next - Q[state][action])
    state = next_state

    if ep % 1000000 == 0 and ep>0:
        print("model data updated.")
        with open(Q_FILE, "w") as f:
            json.dump({str(k): v for k, v in Q.items()}, f)
        image_data = []
        with open("state_file.state", "rb") as f:
            pyboy.load_state(f)

        #with open(IMAGE_FILE, "w") as f:
         #  json.dump([str(h) for h in image_data], f)