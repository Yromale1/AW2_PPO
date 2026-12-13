import time
import json
import numpy as np
import matplotlib.pyplot as plt
import socket
import struct
import torch
import sys

# -----------------------------
# CONSTANTS
# -----------------------------
FOG_ADDR = 0x0202079A
DAY_ADDR = 0x03004420
UNIT_P1 = 0x02022690
UNIT_P2 = 0x02022990
MOV_ADDR = 0x02020CA2

TERRAIN_COLORS = {
    0: (0, 0, 0),               # Empty / default
    1: (120, 120, 120),         # Low mountains / dark gray
    2: (181, 222, 138),         # Plains / Light green
    3: (34, 139, 34),           # Forest / green
    4: (30, 144, 255),          # River - Sea / blue
    5: (169, 169, 169),         # Road / gray
    6: (80, 80, 80),            # Tall mountains / Pipe / medium gray
    7: (0, 255, 255),           # Invention / cyan
    8: (255, 0, 255),           # Reef / magenta
    9: (200, 50, 50),           # OS HQ / dark red-orange
    10: (50, 50, 200),          # OS Base / dark blue
    11: (255, 100, 100),        # OS City / red-orange
    12: (80, 80, 240),          # OS Airport / darker blue-purple
    13: (250, 250, 160),        # OS Port / light yellow-green
    14: (0, 220, 255),          # OS Lab / cyan-blue
    15: (255, 255, 180),        # Neutral HQ / light yellow-brown
    16: (190, 50, 50),          # Neutral Base / dark red (darker)
    17: (220, 120, 120),        # Neutral City / lighter red-orange
    18: (80, 100, 230),         # Neutral Airport / blue-violet
    19: (250, 250, 170),        # Neutral Port / pale yellow-green
    20: (210, 180, 145),        # Neutral Lab / warm beige (adjust)
    21: (255, 190, 100),        # BM HQ / sandy orange
    22: (230, 170, 150),        # BM Base / beige-tan
    23: (210, 160, 135),        # BM City / light brown (adjust)
    24: (185, 145, 115),        # BM Airport / earthy tone (adjust)
    25: (170, 125, 95),         # BM Port / dark brown (adjust)
    26: (200, 220, 185),        # BM Lab / soft green-beige
    27: (180, 140, 60),         # GE HQ / golden amber
    28: (155, 120, 50),         # GE Base / copper-gold (adjust)
    29: (135, 105, 40),         # GE City / bronze (adjust)
    30: (115, 85, 30),          # GE Airport / dark gold (adjust)
    31: (95, 65, 20),           # GE Port / rich amber (adjust)
    32: (190, 220, 155),        # GE Lab / pale green-gold
    33: (150, 180, 60),         # YC HQ / golden lime
    34: (125, 155, 50),         # YC Base / copper-lime (adjust)
    35: (105, 135, 40),         # YC City / bronze-lime (adjust)
    36: (85, 110, 30),          # YC Airport / dark lime (adjust)
    37: (70, 95, 25),           # YC Port / deep yellow-green (adjust)
    38: (210, 200, 165),        # YC Lab / sandy cream (adjust)
}


ARMY_COLORS = {
    0: (255, 0, 0),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 255, 0),
}

UNITS_COST = [
    1000,
    3000,
    4000,
    7000,
    16000,
    22000,
    5000,
    6000,
    15000,
    8000,
    12000,
    20000,
    22000,
    9000,
    5000,
    28000,
    18000,
    12000,
    20000
]

WIN_FRAME = 0xFFFFFFFF  # Special frame indicating a win message
EXIT_FRAME = 0x11111111  # Special frame indicating an exit message
MSG_ACTION = 0
MSG_RESET = 1
PLAYER_ACTION = 2

with open("./data/data.json", "r") as file:
    INFO_DICT = json.load(file)

# -----------------------------
# UTILS
# -----------------------------
def read_bytes_from_memory(addr, size, ewram, iwram, retries=3, delay=0.001):
    """
    Read `size` bytes safely from EWRAM/IWRAM tensors.
    Retry if the read fails.

    Args:
        addr (int): starting memory address
        size (int): number of bytes to read
        ewram (torch.Tensor): EWRAM snapshot tensor (0x40000 bytes)
        iwram (torch.Tensor): IWRAM snapshot tensor (0x8000 bytes)
        retries (int): number of retries if read fails
        delay (float): delay between retries

    Returns:
        bytes or None if all retries fail
    """
    for _ in range(retries):
        try:
            out = bytearray()
            current_addr = addr
            remaining = size

            while remaining > 0:
                if 0x02000000 <= current_addr < 0x02000000 + 0x40000:
                    # EWRAM
                    offset = current_addr - 0x02000000
                    available = 0x40000 - offset
                    chunk_size = min(remaining, available)
                    chunk = ewram[offset:offset + chunk_size]

                elif 0x03000000 <= current_addr < 0x03000000 + 0x8000:
                    # IWRAM
                    offset = current_addr - 0x03000000
                    available = 0x8000 - offset
                    chunk_size = min(remaining, available)
                    chunk = iwram[offset:offset + chunk_size]

                else:
                    raise ValueError(f"Address out of range: {hex(current_addr)}")

                # Convert normalized tensor values back to bytes
                out.extend(chunk.byte().cpu().numpy().tobytes())

                current_addr += chunk_size
                remaining -= chunk_size

            return bytes(out)

        except Exception:
            time.sleep(delay)

    return bytes(0)

def safe_read(addr, size, ewram, iwram, retries=3):
    """Read integer safely from memory blocks."""
    for _ in range(retries):
        b = read_bytes_from_memory(addr, size, ewram, iwram)
        if b is not None and len(b) == size:
            return int.from_bytes(b, "little")
    return -1

def read_unit_from_info(ewram, iwram, address):
    """Read a unit field by field using memory blocks."""
    unit = {}
    unit['id'] = safe_read(address, 1, ewram, iwram, retries=3)
    unit["moved"] = safe_read(address + 1, 1, ewram, iwram, retries=3)
    unit['x'] = safe_read(address + 2, 1, ewram, iwram, retries=3)
    unit['y'] = safe_read(address + 3, 1, ewram, iwram, retries=3)
    hp_ammo = safe_read(address + 4, 1, ewram, iwram, retries=3)
    unit['hp'] = hp_ammo if hp_ammo < 128 else hp_ammo - 128
    unit['ammo'] = 0 if hp_ammo < 128 else 1
    unit['ammo'] += (safe_read(address + 5, 1, ewram, iwram, retries=3) % 8) * 2
    unit['fuel'] = safe_read(address + 6, 1, ewram, iwram, retries=3)
    return unit

# -----------------------------
# CLASS ENVIRONMENT
# -----------------------------
class AdvanceWarsEnv:
    """Class wrapper for Advance Wars using Retro with step/render/reset functions."""

    def __init__(self):
        # -----------------------------
        # Initialize Retro environment
        # -----------------------------
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.conn = None
        self.terrain = None
        self.reward_history = [0.0]
        self.ewram = torch.zeros(0x40000)
        self.iwram = torch.zeros(0x8000)
        self.info = {}
        self.old_info = None

        self.fog_mask = None
        self.mov_mask = None
        self.clear_tiles = 0

        self.units_p1 = []
        self.units_p1_count = {}
        self.old_units_p1 = []
        self.old_units_p1_count = {}

        self.units_p2 = []
        self.units_p2_count = {}
        self.old_units_p2 = []
        self.old_units_p2_count = {}

        self.turn_steps = 0.0
        self.point = 0.0

        self.linear_slope = 0.10
        self.exp_threshold = 1024
        self.max_penalty = 1.0

        self.max_step = 2048
        self.day_state = {}

        # -----------------------------
        # Initialize Matplotlib figure
        # -----------------------------
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 3, figsize=(20, 10))
        self.axes = self.axes.flatten()
        self.axes[0].set_title("Terrain")
        self.axes[1].set_title("Fog")
        self.axes[2].set_title("Units")
        self.axes[3].set_title("Movement")
        for ax in self.axes:
            ax.axis("off")

        self.axes[4].axis("on")

        # Initialize empty images for updating
        self.height, self.width = 20, 30
        self.terrain_img = self.axes[0].imshow(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        self.fog_img = self.axes[1].imshow(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        self.units_img = self.axes[2].imshow(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        self.mov_img = self.axes[3].imshow(np.zeros((self.height, self.width, 3), dtype=np.uint8))

        self.axes[4].set_title("Reward over Time")
        self.axes[4].set_xlabel("Step")
        self.axes[4].set_ylabel("Reward")
        self.axes[4].grid(True)
        self.axes[4].tick_params(axis='both', which='both', direction='in', top=True, right=True)
        self.axes[4].set_xlim(0, 100)  # initial x-axis
        self.axes[4].set_ylim(-1.1, 1.1)  # initial y-axis, adjust to expected reward range
        self.reward_line, = self.axes[4].plot([], [], lw=2, color='orange')

        self.fig.canvas.draw_idle()
        plt.pause(0.01)

    def print_params(self):
        print("-----------------------------")
        print("Environment Parameters:")
        for k, v in self.__dict__.items():
            print(f"{k}: {v}")
        print("-----------------------------\n")

    def reset(self):
        self.send_message(b"", MSG_RESET)
        time.sleep(1)  # Sleep a bit for at least 1 frame to pass
        action = torch.zeros(10, dtype=torch.float32)
        action = action.numpy().tobytes()
        if len(self.reward_history) > self.max_step:
            self.reward_history = [0.0]
            self.turn_steps = 0.0
            self.point = 0.0

        self.info = {}
        self.old_info = None

        self.units_p1 = []
        self.units_p1_count = {}
        self.old_units_p1 = []
        self.old_units_p1_count = {}

        self.units_p2 = []
        self.units_p2_count = {}
        self.old_units_p2 = []
        self.old_units_p2_count = {}

        self.day_state = {}
        self.clear_tiles = 0

        self.send_and_receive(action)
        self.update_info()
        self.render()

        map_grid = self.encode_map(self.terrain, self.fog_mask, self.mov_mask)
        units_grid = self.make_units_grid(self.units_p1, self.units_p2)

        extras = np.array([self.info.get("funds",0), self.info.get("cursor_x", 0), self.info.get("cursor_y", 0), self.info.get("cities", 0),
                           self.info.get("factories", 0), self.info.get("nb_units", 0), self.info.get("nb_units_lost", 0), self.info.get("vs_nb_units", 0),
                           self.info.get("vs_nb_units_lost", 0), self.info.get("map_width", 0), self.info.get("map_height", 0), self.info.get("day", 0)]
                           , dtype=np.float32)

        obs = {
            "map": map_grid,
            "units": units_grid,
            "extras": extras
        }
        return obs, self.info

    def read_map(self, ewram, iwram):
        # -----------------------------
        # Read tiles and fog
        # -----------------------------
        map_height, map_width = self.info.get("map_height", 0), self.info.get("map_width", 0)
        tiles = np.zeros((self.height, self.width), dtype=np.uint8)
        addr = INFO_DICT["map"]["address"]
        for y in range(min(map_height, self.height)):
            for x in range(min(map_width, self.width)):
                b = read_bytes_from_memory(addr, 2, ewram, iwram)
                if b:
                    cities = (b[1] >> 0) & 1
                    nb = b[0]

                    match cities:
                        case 0:
                            if nb in [1, 3, 4, 33, 67]:
                                tiles[y, x] = 2
                            elif nb in [2, 32]:
                                tiles[y, x] = 1
                            elif nb in [8, 9, 10, 11, 12, 13, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50,
                                        51, 52, 53, 55, 56, 57, 58, 60, 61, 72, 73, 74, 75, 76, 79, 80, 81, 82, 83, 84, 85, 87, 88, 89, 90, 91, 92,
                                        93, 94, 95, 104, 105, 106, 107, 108, 109, 110, 117, 120, 121, 122, 123, 124, 125, 126, 127, 136, 137,
                                        138, 139, 143, 146, 147, 152, 153, 154, 155, 156, 157, 158, 159, 168, 169, 170, 171, 175, 176, 178, 179,
                                        182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 200, 201, 205, 206, 207, 208, 210, 211, 214, 215, 216,
                                        217, 218, 219, 220, 221, 222, 223, 232, 233, 234, 235, 236, 239, 242, 243, 248, 249, 250, 251, 252, 253]:
                                tiles[y, x] = 4
                            elif nb in [34, 35]:
                                tiles[y, x] = 6
                            elif nb in [36, 37, 38, 39, 68, 69, 70, 71, 100, 101, 102, 103, 134, 135, 166, 167, 198, 199, 230]:
                                tiles[y, x] = 3
                            elif nb in [19, 20, 21, 22, 54, 64, 65, 66, 96, 97, 98, 128, 129, 130, 131, 132, 133, 160, 161, 162, 163, 164, 165,
                                        192, 193, 194, 195, 196, 197, 224, 225, 226, 227, 228, 229]:
                                tiles[y, x] = 5
                        case 1:
                            if nb in [0, 1, 4, 5, 36, 37, 68, 69, 100, 101, 174]:
                                tiles[y, x] = 5
                            elif nb in [2, 3, 32, 33, 64, 65, 66, 67, 96, 97, 98, 99, 165, 167]:
                                tiles[y, x] = 6
                            elif nb in [6, 7, 38, 39]:
                                tiles[y, x] = 3
                            elif nb in [8, 9, 10, 11, 12, 18, 19, 24, 25, 26, 27, 28, 29, 40, 41, 42, 43, 44, 56, 57]:
                                tiles[y, x] = 4
                            elif nb in [34, 35]:
                                tiles[y, x] = 1
                            elif nb in [104]:
                                tiles[y, x] = 8
                            elif nb in [128, 129, 130, 131, 132, 133, 135, 138, 141, 144, 160, 171, 175]:
                                tiles[y, x] = 7
                            elif nb in [134, 136, 137, 139, 140, 142, 143, 145, 164, 166, 168, 169, 170, 172, 173, 176, 177]:
                                tiles[y, x] = 2
                            else:
                                tmp = 0
                                match nb:
                                    case 192:
                                        tmp = 15
                                    case 193:
                                        tmp = 16
                                    case 194:
                                        tmp = 17
                                    case 195:
                                        tmp = 18
                                    case 196:
                                        tmp = 19
                                    case 197:
                                        tmp = 9
                                    case 198:
                                        tmp = 10
                                    case 199:
                                        tmp = 11
                                    case 200:
                                        tmp = 12
                                    case 201:
                                        tmp = 13
                                    case 202:
                                        tmp = 21
                                    case 203:
                                        tmp = 22
                                    case 204:
                                        tmp = 23
                                    case 205:
                                        tmp = 24
                                    case 206:
                                        tmp = 25
                                    case 207:
                                        tmp = 27
                                    case 208:
                                        tmp = 28
                                    case 209:
                                        tmp = 29
                                    case 210:
                                        tmp = 30
                                    case 211:
                                        tmp = 31
                                    case 212:
                                        tmp = 33
                                    case 213:
                                        tmp = 34
                                    case 214:
                                        tmp = 35
                                    case 215:
                                        tmp = 36
                                    case 216:
                                        tmp = 37
                                    case 217:
                                        tmp = 20
                                    case 218:
                                        tmp = 14
                                    case 219:
                                        tmp = 26
                                    case 220:
                                        tmp = 32
                                    case 221:
                                        tmp = 38
                                
                                tiles[y, x] = tmp
                    
                addr += 2
        return tiles

    def update_info(self):
        self.old_info = self.info
        for k, v in INFO_DICT.items():
            address = v["address"]
            size = v["size"]
            bytes = read_bytes_from_memory(address, size, self.ewram, self.iwram)
            self.info[k] = int.from_bytes(bytes, byteorder="little") if bytes else 0

    def extract_state(self):
        """Extract map tiles, fog mask, and units from memory blocks."""

        self.terrain = self.read_map(self.ewram, self.iwram)
        map_height, map_width = self.info.get("map_height", 0), self.info.get("map_width", 0)

        fog_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        fog_addr = FOG_ADDR
        for y in range(min(map_height, self.height)):
            for x in range(min(map_width, self.width)):
                f = read_bytes_from_memory(fog_addr,1, self.ewram, self.iwram)
                if f:
                    fog_mask[y, x] =  1 if f[0] > 0 else 0
                fog_addr += 1
                if self.fog_mask is not None:
                    diff = int(fog_mask[y, x]) - int(self.fog_mask[y, x])
                    if diff != 0:
                        self.clear_tiles += diff
                

        unit_names = {
            'Anti-Air': 14,
            'Rockets': 11,
            'Md.Tank': 3,
            'Bazooka': 2,
            'Infantry': 1,
            'Artillery': 10,
            'Mech': 6,
            'APC': 7,
            'B-Copter' : 19,
        }

        inverse_unit_names = {v: k for k, v in unit_names.items()}


        # -----------------------------
        # Read units for player 1
        # -----------------------------
        units_p1 = []
        if self.info.get("turn", 0) != 2:
            self.old_units_p1 = self.units_p1
            self.old_units_p1_count = self.units_p1_count
        self.units_p1_count = {k: 0 for k, v in unit_names.items()}  # Regroup units by ID
        unit = read_unit_from_info(self.ewram, self.iwram, UNIT_P1)
        unit['ai'] = 0
        index = 0
        flag_mov = False  # Flag used to check if a unit is selected
        while UNIT_P1 + index * 12 < UNIT_P2:  # 12 bytes -> Size of unit in memory
            if unit["id"] > 0:
                units_p1.append({**unit})
                self.units_p1_count[inverse_unit_names[unit["id"]]] += 1
            if unit["moved"] == 6:
                flag_mov = True
            index += 1
            unit = read_unit_from_info(self.ewram, self.iwram, UNIT_P1 + index * 12)
            unit['ai'] = 0

        mov_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        mov_addr = MOV_ADDR
        for y in range(min(map_height, self.height)):
            for x in range(min(map_width, self.width)):
                f = read_bytes_from_memory(mov_addr, 1, self.ewram, self.iwram)
                f = int.from_bytes(f, "little")
                if f:
                    mov_mask[y, x] = 0 if (f == 255 or not flag_mov) else 1
                mov_addr += 1


        # -----------------------------
        # Read units for player 2
        # -----------------------------
        units_p2 = []
        if self.info.get("turn", 0) != 2:
            self.old_units_p2 = self.units_p2
            self.old_units_p2_count = self.units_p2_count

        self.units_p2_count = {k: 0 for k, v in unit_names.items()}  # Regroup units by ID
        unit = read_unit_from_info(self.ewram, self.iwram, UNIT_P2)
        unit['ai'] = 1
        index = 0
        while UNIT_P2 + index * 12 < UNIT_P2 + 512:  # 512 -> Total bytes for a player's units
            if unit["id"] > 0:
                units_p2.append({**unit})
                self.units_p2_count[inverse_unit_names[unit["id"]]] += 1
            index += 1
            unit = read_unit_from_info(self.ewram, self.iwram, UNIT_P2 + index * 12)
            unit['ai'] = 1

        self.fog_mask = fog_mask
        self.mov_mask = mov_mask
        self.units_p1 = units_p1
        self.units_p2 = units_p2

    def encode_map(self, terrain, fog, mov):
        # terrain, fog: numpy arrays (H, W)
        encoded = (terrain & 0b111111) | ((fog.astype(np.uint8) & 0b1) << 6) | ((mov.astype(np.uint8) & 0b1) << 7)
        return encoded.astype(np.uint8)

    def render(self):
        """Render the map, fog, units, and reward using matplotlib."""
        self.extract_state()
        fog_mask, mov_mask, units_p1, units_p2 = self.fog_mask, self.mov_mask, self.units_p1, self.units_p2
        tiles = self.terrain

        terrain = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        fog = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        mov = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        units_map = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        for y in range(self.height):
            for x in range(self.width):
                terrain[y, x] = TERRAIN_COLORS.get(tiles[y, x], (150, 150, 150))
                fog[y, x] = (255, 255, 255) if fog_mask[y, x] else (0, 0, 0)
                mov[y, x] = (255, 255, 255) if mov_mask[y, x] else (0, 0, 0)

        for u in units_p1 + units_p2:
            px, py = u["x"], u["y"]
            if 0 <= px < self.width and 0 <= py < self.height:
                units_map[py, px] = ARMY_COLORS.get(u["ai"], (255, 255, 255)) if fog_mask[py, px] else (0, 0, 0)

        self.terrain_img.set_data(terrain)
        self.fog_img.set_data(fog)
        self.mov_img.set_data(mov)
        self.units_img.set_data(units_map)

        # -----------------------------
        # Update reward plot
        # -----------------------------
        self.reward_line.set_data(range(len(self.reward_history)), self.reward_history)

        # Update axes limits dynamically
        self.axes[4].set_xlim(0, max(100, len(self.reward_history)))
        current_min = min(self.reward_history) - 1
        current_max = max(self.reward_history) + 1
        self.axes[4].set_ylim(current_min, current_max)

        self.axes[4].relim()
        self.axes[4].autoscale_view()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def make_units_grid(self, units_p1, units_p2):

        grid = np.zeros((self.height, self.width), dtype=np.int32)
        for u1 in units_p1:
            if u1['hp'] <= 0:
                continue
            hp_bucket = min(u1['hp'] // 3, 3)
            code = (u1['ai'] << 6) | (u1['id'] << 2) | hp_bucket
            grid[u1['y'], u1['x']] = code
        for u2 in units_p2:
            if u2['hp'] <= 0:
                continue
            hp_bucket = min(u2['hp'] // 3, 3)
            code = (u2['ai'] << 6) | (u2['id'] << 2) | hp_bucket
            grid[u2['y'], u2['x']] = code
        return grid

    def calculatereward(self):
        reward = 0.0

        cities = self.info.get("cities", 0)
        old_cities = self.old_info.get("cities", 0)
        reward += (cities - old_cities + 5) / 5 - 0.5

        factories = self.info.get("factories", 0)
        old_factories = self.old_info.get("factories", 0)
        reward += (factories - old_factories + 2) / 2 - 0.5  # Normalize between -0.5 and 0.5

        max_tiles = self.width * self.height
        reward += ((self.clear_tiles + max_tiles) / (2 * max_tiles)) * 1 - 0.5 # Normalize between -0.5 and 0.5
        self.clear_tiles = 0

        day = self.info.get("day", 0)
        reward -= (day - 1) * 0.05

        if str(day) not in self.day_state.keys():
            self.day_state[str(day)] = []

        for i, unit in enumerate(self.units_p1):
            if unit["moved"] == 6:  # Moving
                reward += 0.001
            if unit["moved"] == 1 and unit["id"] not in self.day_state[str(day)]:  # Moved
                if self.old_units_p1:
                    old_unit = self.old_units_p1[i]
                    reward += 0.01
                    reward += abs(unit["x"] - old_unit["x"]) * 0.05
                    reward += abs(unit["y"] - old_unit["y"]) * 0.05
                else:
                    reward += 0.1
                self.day_state[str(day)].append(unit["id"])

        if self.old_units_p1_count:
            for k, v in self.units_p1_count.items():
                diff = self.old_units_p1_count.get(k, 0) - v
                reward -= (diff / 8) * 0.75   # Normalize between -0.75 and 0 

        if self.old_units_p2_count:
            print(self.old_units_p2_count)
            print(self.units_p2_count)
            for k, v in self.units_p2_count.items():
                diff = self.old_units_p2_count.get(k, 0) - v
                reward += (diff / 8) * 0.75  # Normalize between 0 and 0.75 

        if self.turn_steps <= self.exp_threshold:
            reward -= (self.turn_steps / self.exp_threshold) * self.linear_slope
        elif self.turn_steps < 4096:
            reward -= min(self.linear_slope + (self.max_penalty - self.linear_slope) * (self.turn_steps - self.exp_threshold) / (self.max_step - self.exp_threshold) ** 0.5, self.max_penalty)
        else:
            reward -= self.max_penalty

        reward += self.point
        self.point = 0.0

        return reward

    def adjust_action(self, action):
        res = torch.zeros(10, dtype=torch.float32)
        if action >= 1:
            action += 1  # No R (position 1)
        if action >= 6:
            action += 2  # No start or select (position 6 and 7)
        res[action] = 1.0
        return res.numpy().tobytes()

    def send_message(self, payload, message_type=0):
        header = struct.pack(">II", len(payload), message_type)
        self.conn.sendall(header + payload)
        
    def send_and_receive(self, action, msg=MSG_ACTION):
        self.send_message(action, msg)
        # Receive 8-byte header
        header = recv_exact(self.conn, 8)
        if not header:
            return None

        length, frame = struct.unpack(">II", header)
        data = recv_exact(self.conn, length)
        if not data:
            return None

        if frame == WIN_FRAME:
            # This is a win message
            try:
                self.point = 1.0
                self.reset()
            except UnicodeDecodeError:
                return "[WIN] Unable to decode message"
        elif frame == EXIT_FRAME:
            # This is an exit message
            try:
                self.point = -1.0
                self.reset()
            except UnicodeDecodeError:
                return "[EXIT] Unable to decode message"
        else:
            # This is a memory snapshot
            mem = np.frombuffer(data, dtype=np.uint8)
            tensor = torch.from_numpy(mem.copy())

            self.ewram = tensor[:0x40000]
            self.iwram = tensor[0x40000:]

    def step(self, action=None):
        """Step forward in the game using a given action or random action."""
        done = False
        if action is None:
            action = torch.zeros(10, dtype=torch.float32)
            pos = np.random.randint(10)
            while pos == 7 or pos == 6 or pos == 1: # NO start, select or R
                pos = np.random.randint(10)
            action[pos] = 1.0
            action = action.numpy().tobytes()
        else:
            action = self.adjust_action(action)
        self.send_and_receive(action)
        self.update_info()
        self.render()
        if self.info.get("turn", 0) != 3:
            self.turn_steps = 0.0
        else:
            self.turn_steps += 1.0
        while self.info.get("turn", -1) != 3:
            action_start = torch.zeros(10, dtype=torch.float32)
            action_start = action_start.numpy().tobytes()
            self.send_and_receive(action_start)
            self.update_info()
            self.render()
            if self.info.get("defeat", 0) != 0:  
                self.send_message(b"", MSG_RESET)
                time.sleep(1) 
                self.point = -1.0

        map_grid = self.encode_map(self.terrain, self.fog_mask, self.mov_mask)
        units_grid = self.make_units_grid(self.units_p1, self.units_p2)

        extras = np.array([self.info.get("funds",0), self.info.get("cursor_x", 0), self.info.get("cursor_y", 0), self.info.get("cities", 0),
                            self.info.get("factories", 0), self.info.get("nb_units", 0), self.info.get("nb_units_lost", 0), self.info.get("vs_nb_units", 0),
                            self.info.get("vs_nb_units_lost", 0), self.info.get("map_width", 0), self.info.get("map_height", 0), self.info.get("day", 0)]
                            , dtype=np.float32)

        obs = {
            "map": map_grid,
            "units": units_grid,
            "extras": extras
        }

        reward = self.calculatereward()

        self.reward_history.append(reward)

        return obs, reward, done, self.info
    
    def manual_step(self):
        """Step forward in the game using a dummy to let human player control."""
        start = time.time()
        done = False
        action = torch.zeros(10, dtype=torch.float32)
        action = action.numpy().tobytes()
        self.send_and_receive(action, PLAYER_ACTION)
        self.update_info()
        self.render()
        if self.info.get("turn", 0) != 3:
            self.turn_steps = 0.0
        else:
            self.turn_steps += 1.0
        while self.info.get("turn", -1) != 3:
            action_start = torch.zeros(10, dtype=torch.float32)
            action_start = action_start.numpy().tobytes()
            self.send_and_receive(action_start)
            self.update_info()
            self.render()
            if self.info.get("defeat", 0) != 0:  
                self.send_message(b"", MSG_RESET)
                time.sleep(1) 
                self.point = -1.0

        map_grid = self.encode_map(self.terrain, self.fog_mask, self.mov_mask)
        units_grid = self.make_units_grid(self.units_p1, self.units_p2)

        extras = np.array([self.info.get("funds",0), self.info.get("cursor_x", 0), self.info.get("cursor_y", 0), self.info.get("cities", 0),
                            self.info.get("factories", 0), self.info.get("nb_units", 0), self.info.get("nb_units_lost", 0), self.info.get("vs_nb_units", 0),
                            self.info.get("vs_nb_units_lost", 0), self.info.get("map_width", 0), self.info.get("map_height", 0), self.info.get("day", 0)]
                            , dtype=np.float32)

        obs = {
            "map": map_grid,
            "units": units_grid,
            "extras": extras
        }

        reward = self.calculatereward()

        self.reward_history.append(reward)

        frame_duration = 1.0 / 25.0
        elapsed = time.time() - start
        if elapsed < frame_duration:
            time.sleep(frame_duration - elapsed)

        return obs, reward, done, self.info

    def close(self):
        """Close the environment and matplotlib figure."""
        plt.close(self.fig)
        self.socket.close()
        sys.exit(1)

# -----------------------------
# USAGE EXAMPLE
# -----------------------------
HOST, PORT = "127.0.0.1", 5000

def recv_exact(sock, size):
    buf = bytearray()

    while len(buf) < size:
        data = sock.recv(size - len(buf))

        if not data:
            raise ConnectionError(
                f"Connection closed: received {len(buf)}/{size} bytes"
            )

        buf.extend(data)

    return bytes(buf)

if __name__ == "__main__":
    env = AdvanceWarsEnv()
    env.print_params()

    # with env.socket as s:
    #     try:
    #         s.bind((HOST, PORT))
    #         s.listen(1)
    #         print(f"Listening on {HOST}:{PORT}...")
    #         conn, addr = s.accept()
    #         print(f"Connected by {addr}")

    #         with conn:
    #             env.conn = conn
    #             while env:
    #                 env.step()
    #         env.close()
    #     except KeyboardInterrupt:
    #         s.close()
