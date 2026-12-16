"""
Drawing interface for a NumPy MNIST network. It contains no network: you pass yours in.

Your network needs (like NN):
    net.forward(X)  X [1, 784] -> probabilities [1, 10]
    net.w1 [784, H]  net.b1 [1, H]  net.w2 [H, 10]  net.b2 [1, 10]
    and after forward: net.first_layer (Z1), net.a1 (ReLU), net.second_layer (Z2)

Usage:
    launch(net)                       # Predict + Train tabs
    launch(net, train_fn=my_train)    # "Train network" button calls my_train(X, y)
    X, y = collect_samples()          # drawing window only, returns your labeled digits
                                      # X [N, 784] float32 in 0..1, y [N] int 0-9
"""
import tkinter as tk
import traceback
from functools import lru_cache
from tkinter import filedialog, messagebox
from types import SimpleNamespace

import numpy as np


GRID = 28
CELL = 14


BG = "#0e1117"
PANEL = "#161b22"
BORDER = "#30363d"
TXT = "#e6edf3"
DIM = "#8b949e"
EDGE = "#232c38"
POS = "#4fc3f7"
NEG = "#ff8a50"
NODE_OFF = "#1c232d"
NODE_BORDER = "#4a5868"
WINNER = "#69f0ae"
BUTTON = "#2d333b"

SHOWN_INPUT = 16
SHOWN_HIDDEN = 18

ISTRAINED_PATH = "config/istrained.json"
SELF_TRAIN_WARNING = (
    "Training with your own digits means the pretrained weights will no longer be used: "
    "the network will use your self-trained weights from now on.\n\n"
    f"To go back to the pretrained weights, open {ISTRAINED_PATH} and set \"selftrained\" to false.\n\n"
    "Do you want to continue?"
)


@lru_cache(maxsize=None)
def _rgb(h):
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def mix(a, b, t):
    t = max(0.0, min(1.0, float(t)))
    ra, rb = _rgb(a), _rgb(b)
    return "#%02x%02x%02x" % tuple(int(ra[i] + (rb[i] - ra[i]) * t) for i in range(3))


def gray(v):
    g = int(max(0.0, min(1.0, float(v))) * 255)
    return "#%02x%02x%02x" % (g, g, g)


def signed_color(v, scale):
    """Blue for positive values, orange for negative ones."""
    t = 0.0 if scale <= 0 else min(1.0, abs(v) / scale)
    return mix(NODE_OFF, POS if v >= 0 else NEG, 0.25 + 0.75 * t if v != 0 else 0)


def ease(t):
    return 1 - (1 - t) ** 3


def resize(a, nh, nw):
    h, w = a.shape
    ys = np.linspace(0, h - 1, nh) if nh > 1 else np.array([(h - 1) / 2])
    xs = np.linspace(0, w - 1, nw) if nw > 1 else np.array([(w - 1) / 2])
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bottom = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def preprocess(img):
    """MNIST style: crop, scale into a 20x20 box and center by center of mass."""
    if img.max() <= 0:
        return img.copy()
    ys, xs = np.nonzero(img > 0)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = resize(crop, nh, nw)

    out = np.zeros((GRID, GRID))
    top, left = (GRID - nh) // 2, (GRID - nw) // 2
    out[top:top + nh, left:left + nw] = small

    rows, cols = np.indices(out.shape)
    total = out.sum()
    cy, cx = (rows * out).sum() / total, (cols * out).sum() / total
    dy = int(round((GRID - 1) / 2 - cy))
    dx = int(round((GRID - 1) / 2 - cx))
    dy = max(-top, min(GRID - (top + nh), dy))
    dx = max(-left, min(GRID - (left + nw), dx))
    out = np.roll(out, (dy, dx), axis=(0, 1))
    return np.clip(out, 0.0, 1.0)


class App:
    W, H = 860, 480
    PREV = (20, 190, 4)

    def __init__(self, root, net=None, train_fn=None):
        self.root = root
        self.net = net
        self.train_fn = train_fn
        self.hidden = int(np.shape(net.w1)[1]) if net is not None else 0
        self.img = np.zeros((GRID, GRID))
        self.cells = [[0] * GRID for _ in range(GRID)]
        self.brush = tk.DoubleVar(value=1.2)
        self.center = tk.BooleanVar(value=True)
        self.speed = tk.DoubleVar(value=1.0)
        self.selected_label = None
        self.samples_X, self.samples_y = [], []
        self.mode = "predict" if net is not None else "train"
        self.console = None
        self._last = None
        self._after = None
        self._gen = None
        self.pulses = []
        self.rng = np.random.default_rng()

        self._build_ui()
        if net is not None:
            self._build_network()
            self._reset_visual()
        self._set_mode(self.mode)
        self._update_counts()


    def _build_ui(self):
        r = self.root
        r.title("MNIST NumPy · Draw a digit" if self.net is not None else "MNIST NumPy · Draw your training digits")
        r.configure(bg=BG)
        r.resizable(False, False)

        left = tk.Frame(r, bg=BG)
        left.grid(row=0, column=0, sticky="n", padx=(16, 8), pady=12)

        tk.Label(left, text="Draw a digit (0–9)", font=("Segoe UI", 15, "bold"),
                 fg=TXT, bg=BG).pack(anchor="w")
        tk.Label(left, text="28 × 28 grid = 784 pixels · black & white",
                 font=("Segoe UI", 9), fg=DIM, bg=BG).pack(anchor="w", pady=(0, 6))

        self.mode_buttons = {}
        if self.net is not None:
            tabs = tk.Frame(left, bg=BG)
            tabs.pack(fill="x", pady=(0, 8))
            for name, text in (("predict", "Predict"), ("train", "Train with my digits")):
                b = tk.Button(tabs, text=text, font=("Segoe UI", 10, "bold"), relief="flat", bd=0, padx=12,
                              pady=5, cursor="hand2", command=lambda n=name: self._set_mode(n))
                b.pack(side="left", padx=(0, 6))
                self.mode_buttons[name] = b

        side = GRID * CELL
        self.board = tk.Canvas(left, width=side, height=side, bg="black", highlightthickness=1,
                               highlightbackground=BORDER, cursor="crosshair")
        self.board.pack()
        for row in range(GRID):
            for col in range(GRID):
                self.cells[row][col] = self.board.create_rectangle(
                    col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL, fill="black", outline="#151515")
        self.board.bind("<Button-1>", lambda e: self._stroke(e, 1.0, new=True))
        self.board.bind("<B1-Motion>", lambda e: self._stroke(e, 1.0))
        self.board.bind("<Button-3>", lambda e: self._stroke(e, 0.0, new=True))
        self.board.bind("<B3-Motion>", lambda e: self._stroke(e, 0.0))
        self.board.bind("<ButtonRelease-1>", lambda e: setattr(self, "_last", None))
        self.board.bind("<ButtonRelease-3>", lambda e: setattr(self, "_last", None))

        options = tk.Frame(left, bg=BG)
        options.pack(fill="x", pady=(8, 0))
        tk.Label(options, text="Brush:", fg=DIM, bg=BG, font=("Segoe UI", 9)).pack(side="left")
        for name, value in (("Thin", 0.8), ("Medium", 1.2), ("Thick", 1.7)):
            tk.Radiobutton(options, text=name, value=value, variable=self.brush, fg=TXT, bg=BG,
                           selectcolor=PANEL, activebackground=BG, activeforeground=TXT,
                           font=("Segoe UI", 9)).pack(side="left")
        tk.Checkbutton(left, text="Center and scale like MNIST (20×20 inside 28×28)",
                       variable=self.center, fg=TXT, bg=BG, selectcolor=PANEL, activebackground=BG,
                       activeforeground=TXT, font=("Segoe UI", 9)).pack(anchor="w")

        style = dict(font=("Segoe UI", 11, "bold"), relief="flat", bd=0, padx=14, pady=7,
                     cursor="hand2", activeforeground=BG)
        small = dict(font=("Segoe UI", 9, "bold"), relief="flat", bd=0, padx=10, pady=5,
                     cursor="hand2", activeforeground=BG)

        # Predict panel
        self.f_predict = tk.Frame(left, bg=BG)
        buttons = tk.Frame(self.f_predict, bg=BG)
        buttons.pack(fill="x", pady=(8, 4))
        tk.Button(buttons, text="Send to network  ▶", bg=POS, fg=BG, activebackground=TXT,
                  command=self.send, **style).pack(side="left")
        tk.Button(buttons, text="Clear", bg=BUTTON, fg=TXT, activebackground=DIM,
                  command=self.clear, **style).pack(side="left", padx=8)
        speed = tk.Frame(self.f_predict, bg=BG)
        speed.pack(fill="x")
        tk.Label(speed, text="Animation speed:", fg=DIM, bg=BG, font=("Segoe UI", 9)).pack(side="left")
        tk.Scale(speed, from_=0.25, to=4.0, resolution=0.25, orient="horizontal", variable=self.speed,
                 length=150, showvalue=True, fg=TXT, bg=BG, troughcolor=PANEL, highlightthickness=0,
                 font=("Segoe UI", 8)).pack(side="left", padx=6)
        tk.Label(self.f_predict, text="Left click: draw · Right click: erase · Enter: send · Del/Esc: clear",
                 fg=DIM, bg=BG, font=("Segoe UI", 8)).pack(anchor="w", pady=(2, 8))
        box = tk.Frame(self.f_predict, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        box.pack(fill="x")
        tk.Label(box, text="Prediction", fg=DIM, bg=PANEL, font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(6, 0))
        row = tk.Frame(box, bg=PANEL)
        row.pack(fill="x", padx=10, pady=(0, 8))
        self.lbl_pred = tk.Label(row, text="—", fg=WINNER, bg=PANEL, font=("Segoe UI", 34, "bold"), width=2)
        self.lbl_pred.pack(side="left")
        self.lbl_conf = tk.Label(row, text="Draw a number and press\n“Send to network”", fg=TXT, bg=PANEL,
                                 font=("Segoe UI", 11), justify="left")
        self.lbl_conf.pack(side="left", padx=10)
        if self.net is not None:
            tk.Label(self.f_predict, text=f"Network: 784 → {self.hidden} (ReLU) → 10 (Softmax)", fg=DIM,
                     bg=BG, font=("Segoe UI", 8)).pack(anchor="w", pady=(8, 0))

        # Train panel
        self.f_train = tk.Frame(left, bg=BG)
        tk.Label(self.f_train, text="This digit is:", fg=TXT, bg=BG,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 2))
        picker = tk.Frame(self.f_train, bg=BG)
        picker.pack(fill="x")
        self.label_buttons = []
        for k in range(10):
            b = tk.Button(picker, text=str(k), width=2, font=("Segoe UI", 11, "bold"), relief="flat", bd=0,
                          bg=BUTTON, fg=TXT, activebackground=WINNER, cursor="hand2",
                          command=lambda k=k: self._pick_label(k))
            b.pack(side="left", padx=(0, 4), ipady=2)
            self.label_buttons.append(b)
        actions = tk.Frame(self.f_train, bg=BG)
        actions.pack(fill="x", pady=(8, 4))
        tk.Button(actions, text="Add sample  +", bg=WINNER, fg=BG, activebackground=TXT,
                  command=self.add_sample, **style).pack(side="left")
        tk.Button(actions, text="Clear", bg=BUTTON, fg=TXT, activebackground=DIM,
                  command=self.clear_board, **style).pack(side="left", padx=8)
        self.lbl_counts = tk.Label(self.f_train, text="", fg=TXT, bg=PANEL, font=("Consolas", 9),
                                   justify="left", anchor="w", padx=10, pady=6, highlightthickness=1,
                                   highlightbackground=BORDER)
        self.lbl_counts.pack(fill="x", pady=(4, 6))
        data = tk.Frame(self.f_train, bg=BG)
        data.pack(fill="x")
        if self.net is not None:
            tk.Button(data, text="Train network", bg=POS, fg=BG, activebackground=TXT,
                      command=self.train, **small).pack(side="left")
        else:
            tk.Button(data, text="Done  ✔", bg=POS, fg=BG, activebackground=TXT,
                      command=self.finish, **small).pack(side="left")
        tk.Button(data, text="Save samples…", bg=BUTTON, fg=TXT, activebackground=DIM,
                  command=self.save_samples, **small).pack(side="left", padx=6)
        tk.Button(data, text="Discard samples", bg=BUTTON, fg=TXT, activebackground=DIM,
                  command=self.discard_samples, **small).pack(side="left")
        self.lbl_train = tk.Label(self.f_train, text="Draw a digit, pick which one it is and add it.",
                                  fg=DIM, bg=BG, font=("Segoe UI", 9), justify="left", wraplength=side)
        self.lbl_train.pack(anchor="w", pady=(6, 0))
        tk.Label(self.f_train, text="Left click: draw · Right click: erase · 0-9: pick label · Enter: add",
                 fg=DIM, bg=BG, font=("Segoe UI", 8)).pack(anchor="w", pady=(2, 0))

        if self.net is not None:
            right = tk.Frame(r, bg=BG)
            right.grid(row=0, column=1, sticky="n", padx=(8, 16), pady=12)
            self.lbl_phase = tk.Label(right, text="Network idle", fg=TXT, bg=BG,
                                      font=("Segoe UI", 12, "bold"), anchor="w")
            self.lbl_phase.pack(fill="x")
            self.lbl_ops = tk.Label(right, text=" ", fg=DIM, bg=BG, font=("Consolas", 9), anchor="w")
            self.lbl_ops.pack(fill="x", pady=(0, 4))
            self.cv = tk.Canvas(right, width=self.W, height=self.H, bg=PANEL, highlightthickness=1,
                                highlightbackground=BORDER)
            self.cv.pack()
            self.console = tk.Text(right, height=9, width=1, bg="#0b0e13", fg="#a5d6a7", font=("Consolas", 9),
                                   relief="flat", highlightthickness=1, highlightbackground=BORDER,
                                   state="disabled", padx=8, pady=6)
            self.console.pack(fill="x", pady=(8, 0))
            self.console.tag_configure("h", foreground=POS)
            self.console.tag_configure("ok", foreground=WINNER)
            self.console.tag_configure("dim", foreground=DIM)
            self.console.tag_configure("err", foreground=NEG)

        r.bind("<Return>", lambda e: self.send() if self.mode == "predict" else self.add_sample())
        r.bind("<Delete>", lambda e: self.clear())
        r.bind("<Escape>", lambda e: self.clear())
        r.bind("<Key>", self._on_key)

    def _set_mode(self, mode):
        self.mode = mode
        if mode == "predict":
            self.f_train.pack_forget()
            self.f_predict.pack(fill="x")
        else:
            self._stop()
            self.f_predict.pack_forget()
            self.f_train.pack(fill="x")
        for name, b in self.mode_buttons.items():
            on = name == mode
            b.configure(bg=POS if on else BUTTON, fg=BG if on else TXT, activebackground=TXT if on else DIM)
        if self.net is not None:
            self.lbl_phase.configure(text="Network idle" if mode == "predict"
                                     else "Training mode: draw a digit, pick its label and add it")
            self.lbl_ops.configure(text=" ")

    def _on_key(self, e):
        if self.mode == "train" and e.char and e.char in "0123456789":
            self._pick_label(int(e.char))


    def _build_network(self):
        cv = self.cv
        H = self.hidden
        self.n_in = SHOWN_INPUT
        self.n_hid = min(SHOWN_HIDDEN, H)

        px, py, z = self.PREV
        side = GRID * z
        self.x_in, self.x_hid, self.x_out = 245, 440, 625
        self.bar_x, self.bar_w = 660, 130

        y_in = np.linspace(62, 458, self.n_in)
        y_hid = np.linspace(62, 458, self.n_hid)
        y_out = np.linspace(72, 448, 10)
        self.pos_in = [(self.x_in, y) for y in y_in]
        self.pos_hid = [(self.x_hid, y) for y in y_hid]
        self.pos_out = [(self.x_out, y) for y in y_out]
        r_in, r_hid, r_out = 8, 8, 15

        def title(x, text, sub):
            cv.create_text(x, 16, text=text, fill=TXT, font=("Segoe UI", 9, "bold"))
            cv.create_text(x, 32, text=sub, fill=DIM, font=("Segoe UI", 8))

        title(px + side / 2, "Image", "28 × 28")
        title(self.x_in, "Input X", f"784 (showing {self.n_in})")
        title(self.x_hid, "Hidden · ReLU", f"{H} (showing {self.n_hid})")
        title(self.x_out + 60, "Output · Softmax", "10 digits → probability")

        self.prev_item = cv.create_image(px, py, anchor="nw")
        cv.create_rectangle(px - 1, py - 1, px + side + 1, py + side + 1, outline=BORDER)
        cv.create_text(px + side / 2, py + side + 14, text="what the network sees", fill=DIM, font=("Segoe UI", 8))
        self.scan = cv.create_rectangle(0, 0, 0, 0, outline=POS, width=2, state="hidden")
        self.flatten_lines = [cv.create_line(px + side + 2, py + side / 2, x - r_in, y, fill=EDGE)
                              for x, y in self.pos_in]

        self.edges_ih = []
        for a, (x0, y0) in enumerate(self.pos_in):
            for b, (x1, y1) in enumerate(self.pos_hid):
                self.edges_ih.append((cv.create_line(x0 + r_in, y0, x1 - r_hid, y1, fill=EDGE),
                                      a, b, x0 + r_in, y0, x1 - r_hid, y1))
        self.edges_ho = []
        for a, (x0, y0) in enumerate(self.pos_hid):
            for b, (x1, y1) in enumerate(self.pos_out):
                self.edges_ho.append((cv.create_line(x0 + r_hid, y0, x1 - r_out, y1, fill=EDGE),
                                      a, b, x0 + r_hid, y0, x1 - r_out, y1))

        self.nodes_in = [cv.create_oval(x - r_in, y - r_in, x + r_in, y + r_in, fill=NODE_OFF, outline=NODE_BORDER)
                         for x, y in self.pos_in]
        self.nodes_hid = [cv.create_oval(x - r_hid, y - r_hid, x + r_hid, y + r_hid, fill=NODE_OFF,
                                         outline=NODE_BORDER) for x, y in self.pos_hid]
        self.hid_labels = [cv.create_text(x + 12, y - 9, text="", fill=DIM, font=("Consolas", 7), anchor="w")
                           for x, y in self.pos_hid]
        self.nodes_out, self.rings, self.bars, self.pcts = [], [], [], []
        for d, (x, y) in enumerate(self.pos_out):
            self.rings.append(cv.create_oval(x - r_out - 5, y - r_out - 5, x + r_out + 5, y + r_out + 5,
                                             outline=WINNER, width=3, state="hidden"))
            self.nodes_out.append(cv.create_oval(x - r_out, y - r_out, x + r_out, y + r_out,
                                                 fill=NODE_OFF, outline=NODE_BORDER, width=2))
            cv.create_text(x, y, text=str(d), fill=TXT, font=("Segoe UI", 11, "bold"))
            cv.create_rectangle(self.bar_x, y - 7, self.bar_x + self.bar_w, y + 7, fill="#1f2630", outline="")
            self.bars.append(cv.create_rectangle(self.bar_x, y - 7, self.bar_x, y + 7, fill=POS, outline=""))
            self.pcts.append(cv.create_text(self.bar_x + self.bar_w + 8, y, text="", fill=TXT,
                                            font=("Consolas", 9), anchor="w"))
        self.last_ih = np.full(len(self.edges_ih), -1.0)
        self.last_ho = np.full(len(self.edges_ho), -1.0)

    def _reset_visual(self):
        if self.net is None:
            return
        cv = self.cv
        self._clear_pulses()
        for it, *_ in self.edges_ih + self.edges_ho:
            cv.itemconfigure(it, fill=EDGE, width=1)
        for it in self.flatten_lines:
            cv.itemconfigure(it, fill=EDGE, width=1)
        for it in self.nodes_in + self.nodes_hid + self.nodes_out:
            cv.itemconfigure(it, fill=NODE_OFF)
        for it in self.hid_labels:
            cv.itemconfigure(it, text="")
        for d, (_, y) in enumerate(self.pos_out):
            cv.coords(self.bars[d], self.bar_x, y - 7, self.bar_x, y + 7)
            cv.itemconfigure(self.bars[d], fill=POS)
            cv.itemconfigure(self.pcts[d], text="", fill=TXT)
            cv.itemconfigure(self.rings[d], state="hidden")
        cv.itemconfigure(self.scan, state="hidden")
        self.last_ih[:] = -1
        self.last_ho[:] = -1
        self._set_preview(np.zeros((GRID, GRID)))

    def _set_preview(self, img):
        photo = tk.PhotoImage(width=GRID, height=GRID)
        photo.put(" ".join("{" + " ".join(gray(v) for v in row) + "}" for row in img))
        self.prev_photo = photo.zoom(self.PREV[2])
        self.cv.itemconfigure(self.prev_item, image=self.prev_photo)


    def _stroke(self, ev, value, new=False):
        x, y = ev.x / CELL, ev.y / CELL
        if new or self._last is None:
            points = [(x, y)]
        else:
            x0, y0 = self._last
            steps = max(1, int(np.hypot(x - x0, y - y0) / 0.3))
            points = [(x0 + (x - x0) * i / steps, y0 + (y - y0) * i / steps) for i in range(1, steps + 1)]
        self._last = (x, y)
        rad = self.brush.get() if value > 0 else max(1.2, self.brush.get())
        reach = int(np.ceil(rad))
        for cx, cy in points:
            for row in range(int(cy) - reach, int(cy) + reach + 1):
                for col in range(int(cx) - reach, int(cx) + reach + 1):
                    if 0 <= row < GRID and 0 <= col < GRID and self.img[row, col] != value \
                            and np.hypot(col + 0.5 - cx, row + 0.5 - cy) <= rad:
                        self.img[row, col] = value
                        self.board.itemconfigure(self.cells[row][col], fill="white" if value else "black")

    def clear_board(self):
        self.img[:] = 0
        for row in range(GRID):
            for col in range(GRID):
                self.board.itemconfigure(self.cells[row][col], fill="black")

    def clear(self):
        self.clear_board()
        if self.mode != "predict" or self.net is None:
            return
        self._stop()
        self._reset_visual()
        self.lbl_phase.configure(text="Network idle")
        self.lbl_ops.configure(text=" ")
        self.lbl_pred.configure(text="—")
        self.lbl_conf.configure(text="Draw a number and press\n“Send to network”")

    def _network_input(self):
        img = preprocess(self.img) if self.center.get() else self.img.copy()
        return img, img.reshape(1, GRID * GRID)


    def _log(self, text, tag=None):
        c = self.console
        if c is None:
            return
        c.configure(state="normal")
        c.insert("end", text + "\n", tag or ())
        lines = int(c.index("end-1c").split(".")[0])
        if lines > 400:
            c.delete("1.0", f"{lines - 400}.0")
        c.see("end")
        c.configure(state="disabled")

    def _phase(self, text):
        self.lbl_phase.configure(text=text)
        self._log("▶ " + text, "h")


    def _pick_label(self, k):
        self.selected_label = k
        for i, b in enumerate(self.label_buttons):
            on = i == k
            b.configure(bg=WINNER if on else BUTTON, fg=BG if on else TXT)

    def _train_msg(self, text, tag=None):
        self.lbl_train.configure(text=text, fg={"ok": WINNER, "err": NEG}.get(tag, DIM))
        self._log(text, tag)

    def _update_counts(self):
        counts = np.bincount(np.array(self.samples_y, dtype=int), minlength=10)
        row1 = "   ".join(f"{k}: {counts[k]:<3}" for k in range(5))
        row2 = "   ".join(f"{k}: {counts[k]:<3}" for k in range(5, 10))
        self.lbl_counts.configure(text=f"Samples: {len(self.samples_y)}\n{row1}\n{row2}")

    def add_sample(self):
        if self.img.max() <= 0:
            self._train_msg("Draw a digit first.", "err")
            return
        if self.selected_label is None:
            self._train_msg("Pick which digit it is (0-9) first.", "err")
            return
        _, x = self._network_input()
        self.samples_X.append(x[0].astype(np.float32))
        self.samples_y.append(self.selected_label)
        self._update_counts()
        self._train_msg(f"Added sample #{len(self.samples_y)} labeled as {self.selected_label}.", "ok")
        self.clear_board()

    def get_samples(self):
        """Your drawn digits: X [N, 784] float32 in 0..1, y [N] int."""
        if not self.samples_y:
            return np.zeros((0, GRID * GRID), dtype=np.float32), np.zeros(0, dtype=int)
        return np.stack(self.samples_X), np.array(self.samples_y, dtype=int)

    def train(self):
        if not self.samples_y:
            self._train_msg("Add some samples first.", "err")
            return
        if self.train_fn is None:
            self._train_msg("No training function given. Use launch(net, train_fn=your_function).", "err")
            return
        if not self._confirm_self_training():
            self._train_msg("Training cancelled. The pretrained weights are still in use.")
            return
        X, y = self.get_samples()
        self._train_msg(f"Training on {len(y)} samples…")
        self.root.config(cursor="watch")
        self.root.update()
        try:
            self.train_fn(X, y)
        except Exception as e:
            traceback.print_exc()
            self._train_msg(f"Training failed: {e}", "err")
        else:
            self._train_msg(f"Training done with {len(y)} samples. Go to Predict to test it.", "ok")
        finally:
            self.root.config(cursor="")

    def _confirm_self_training(self):
        return messagebox.askokcancel("Pretrained weights will stop being used", SELF_TRAIN_WARNING,
                                      icon="warning", parent=self.root)

    def finish(self):
        """'Done' button of collect_samples(): your digits are returned to be trained on."""
        if self.samples_y and not self._confirm_self_training():
            self._train_msg("Cancelled. Your samples are kept; press Done again when ready.")
            return
        self.root.destroy()

    def save_samples(self):
        if not self.samples_y:
            self._train_msg("There are no samples to save.", "err")
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".npz", initialfile="my_digits.npz",
                                            filetypes=[("NumPy archive", "*.npz")])
        if not path:
            return
        X, y = self.get_samples()
        np.savez_compressed(path, X=X, y=y)
        self._train_msg(f"Saved {len(y)} samples to {path} (keys: X, y).", "ok")

    def discard_samples(self):
        if not self.samples_y:
            return
        if messagebox.askyesno("Discard samples", f"Delete the {len(self.samples_y)} samples you drew?",
                               parent=self.root):
            self.samples_X, self.samples_y = [], []
            self._update_counts()
            self._train_msg("Samples discarded.")

    # ----------------------------------------------------------- prediction
    def send(self):
        if self.net is None:
            return
        self._stop()
        if self.img.max() <= 0:
            self._log("Draw something on the board before sending it to the network.", "dim")
            return
        img, x = self._network_input()
        z1, a1, z2, p = self._run_network(x)
        d = SimpleNamespace(img=img, x=x[0], z1=z1, a1=a1, z2=z2, p=p, pred=int(np.argmax(p)))
        d.idx_in = self._pick_inputs(d.x)
        d.idx_hid = self._pick_hidden(z1)
        self._reset_visual()
        self.lbl_pred.configure(text="…")
        self.lbl_conf.configure(text="The network is thinking…")
        self._gen = self._animation(d)
        self._step()

    def _run_network(self, x):
        p = self.net.forward(x)
        try:
            z1, a1, z2 = self.net.first_layer, self.net.a1, self.net.second_layer
        except AttributeError as err:
            raise AttributeError("After forward(X) the network must have first_layer, a1 and second_layer") from err
        return tuple(np.asarray(v, dtype=np.float64).reshape(-1) for v in (z1, a1, z2, p))

    def _pick_inputs(self, x):
        active = np.flatnonzero(x > 0)
        inactive = np.flatnonzero(x == 0)
        k = min(len(active), self.n_in - min(4, len(inactive)))
        sel = active[np.linspace(0, len(active) - 1, k).astype(int)] if k > 0 else np.array([], int)
        rest = self.n_in - len(sel)
        if rest > 0:
            sel = np.concatenate([sel, self.rng.choice(inactive, rest, replace=False)])
        return np.sort(sel)

    def _pick_hidden(self, z1):
        order = np.argsort(-z1)
        n_pos = min(self.n_hid * 2 // 3, int((z1 > 0).sum()))
        sel = list(order[:n_pos])
        rest = list(np.flatnonzero(z1 <= 0))
        if len(rest) < self.n_hid - n_pos:
            rest = list(order[n_pos:])
        sel += list(self.rng.choice(rest, self.n_hid - n_pos, replace=False))
        return np.sort(np.array(sel, dtype=int))

    def _stop(self):
        if self._after is not None:
            self.root.after_cancel(self._after)
        self._after = None
        self._gen = None
        if self.net is not None:
            self._clear_pulses()

    def _step(self):
        if self._gen is None:
            return
        try:
            wait = next(self._gen)
        except StopIteration:
            self._gen = None
            self._after = None
            return
        self._after = self.root.after(max(1, int(wait / self.speed.get())), self._step)

    def _launch_pulse(self, edge, color, speed=0.14):
        it, _, _, x0, y0, x1, y1 = edge
        p = self.cv.create_oval(x0 - 3, y0 - 3, x0 + 3, y0 + 3, fill=color, outline="")
        self.pulses.append([p, x0, y0, x1, y1, 0.0, speed])

    def _move_pulses(self):
        alive = []
        for p in self.pulses:
            p[5] += p[6]
            if p[5] >= 1:
                self.cv.delete(p[0])
                continue
            x = p[1] + (p[3] - p[1]) * p[5]
            y = p[2] + (p[4] - p[2]) * p[5]
            self.cv.coords(p[0], x - 3, y - 3, x + 3, y + 3)
            alive.append(p)
        self.pulses = alive

    def _clear_pulses(self):
        for p in self.pulses:
            self.cv.delete(p[0])
        self.pulses = []

    def _paint_edges(self, edges, last, heat, colors, strength):
        for e, (it, *_) in enumerate(edges):
            h = round(float(heat[e] * strength[e]), 2)
            if h != last[e]:
                last[e] = h
                self.cv.itemconfigure(it, fill=mix(EDGE, colors[e], h), width=1 + 2 * h)

    def _animation(self, d):
        cv = self.cv
        H = self.hidden
        w1, w2 = np.asarray(self.net.w1), np.asarray(self.net.w2)
        b1, b2 = np.asarray(self.net.b1).reshape(-1), np.asarray(self.net.b2).reshape(-1)
        px, py, z = self.PREV
        mult1, mult2 = 784 * H, H * 10

        # 1. Flatten
        self._phase("1/5 · Flattening the 28×28 image → vector X of shape [1, 784]")
        self._log(f"   X = image.reshape(1, 784)   → {int((d.x > 0).sum())} of 784 pixels on", "dim")
        self._set_preview(d.img)
        cv.itemconfigure(self.scan, state="normal")
        node_row = d.idx_in // GRID
        for row in range(GRID):
            cv.coords(self.scan, px - 1, py + row * z - 1, px + GRID * z + 1, py + (row + 1) * z + 1)
            for k, i in enumerate(d.idx_in):
                if node_row[k] == row:
                    cv.itemconfigure(self.nodes_in[k], fill=gray(d.x[i]))
                    cv.itemconfigure(self.flatten_lines[k], fill=POS if d.x[i] > 0 else NODE_BORDER, width=2)
            self.lbl_ops.configure(text=f"pixels read: {(row + 1) * GRID:>3} / 784")
            yield 22
        cv.itemconfigure(self.scan, state="hidden")
        for it in self.flatten_lines:
            cv.itemconfigure(it, fill=EDGE, width=1)

        # 2. X @ W1 + b1
        self._phase(f"2/5 · Multiplying weights: Z1 = X · W1 + b1    [1,784] @ [784,{H}] + [1,{H}]")
        col_ih, str_ih = [], []
        contrib = np.array([d.x[d.idx_in[a]] * w1[d.idx_in[a], d.idx_hid[b]] for _, a, b, *_ in self.edges_ih])
        mx = np.abs(contrib).max() or 1.0
        for e, (_, a, b, *_) in enumerate(self.edges_ih):
            w = w1[d.idx_in[a], d.idx_hid[b]]
            col_ih.append(POS if (contrib[e] if contrib[e] != 0 else w) >= 0 else NEG)
            str_ih.append(0.3 if contrib[e] == 0 else 0.55 + 0.45 * abs(contrib[e]) / mx)
        str_ih = np.array(str_ih)
        heat = np.zeros(len(self.edges_ih))
        scale_z1 = np.abs(d.z1[d.idx_hid]).max() or 1.0
        lines = self._layer1_text(d, w1, b1)
        active_in = [e for e, (_, a, *_r) in enumerate(self.edges_ih) if d.x[d.idx_in[a]] > 0] or list(range(len(self.edges_ih)))
        F = 64
        for f in range(F):
            t = ease((f + 1) / F)
            heat[self.rng.choice(len(self.edges_ih), 26, replace=False)] = 1.0
            self._paint_edges(self.edges_ih, self.last_ih, heat, col_ih, str_ih)
            heat *= 0.75
            for e in self.rng.choice(active_in, 3):
                self._launch_pulse(self.edges_ih[e], col_ih[e])
            for k, j in enumerate(d.idx_hid):
                cv.itemconfigure(self.nodes_hid[k], fill=signed_color(d.z1[j] * t, scale_z1))
            self.lbl_ops.configure(text=f"x·w multiplications: {int(mult1 * t):>9,} / {mult1:,}    "
                                        f"biases added: {int(H * t):>4} / {H}")
            if f % 2 == 0 and lines:
                self._log(*lines.pop(0))
            self._move_pulses()
            yield 32
        while lines:
            self._log(*lines.pop(0))
            yield 20
        self._clear_pulses()
        for k, j in enumerate(d.idx_hid):
            cv.itemconfigure(self.hid_labels[k], text=f"{d.z1[j]:+.2f}")

        # 3. ReLU
        off = int((d.z1 <= 0).sum())
        self._phase("3/5 · ReLU activation: A1 = max(0, Z1)")
        for f in range(18):
            t = (f + 1) / 18
            for k, j in enumerate(d.idx_hid):
                if d.z1[j] <= 0:
                    cv.itemconfigure(self.nodes_hid[k], fill=mix(signed_color(d.z1[j], scale_z1), "#0f1319", t))
                    cv.itemconfigure(self.hid_labels[k], text="0.00" if t > 0.5 else f"{d.z1[j]:+.2f}")
            heat *= 0.7
            self._paint_edges(self.edges_ih, self.last_ih, heat, col_ih, str_ih)
            yield 35
        self._log(f"   {off} of {H} neurons have z ≤ 0 and switch off; {H - off} stay active", "dim")
        self.lbl_ops.configure(text=f"active neurons: {H - off} / {H}    switched off by ReLU: {off}")
        yield 250

        # 4. A1 @ W2 + b2
        self._phase(f"4/5 · Multiplying weights: Z2 = A1 · W2 + b2    [1,{H}] @ [{H},10] + [1,10]")
        col_ho, str_ho = [], []
        contrib2 = np.array([d.a1[d.idx_hid[a]] * w2[d.idx_hid[a], b] for _, a, b, *_ in self.edges_ho])
        mx2 = np.abs(contrib2).max() or 1.0
        for e, (_, a, b, *_) in enumerate(self.edges_ho):
            col_ho.append(POS if contrib2[e] >= 0 else NEG)
            str_ho.append(0.12 if contrib2[e] == 0 else 0.5 + 0.5 * abs(contrib2[e]) / mx2)
        str_ho = np.array(str_ho)
        heat2 = np.zeros(len(self.edges_ho))
        scale_z2 = np.abs(d.z2).max() or 1.0
        lines = self._layer2_text(d, w2, b2)
        active_hid = [e for e, (_, a, *_r) in enumerate(self.edges_ho) if d.a1[d.idx_hid[a]] > 0] or list(range(len(self.edges_ho)))
        F = 54
        for f in range(F):
            t = ease((f + 1) / F)
            heat2[self.rng.choice(len(self.edges_ho), 20, replace=False)] = 1.0
            self._paint_edges(self.edges_ho, self.last_ho, heat2, col_ho, str_ho)
            heat2 *= 0.75
            heat *= 0.8
            self._paint_edges(self.edges_ih, self.last_ih, heat, col_ih, str_ih)
            for e in self.rng.choice(active_hid, 3):
                self._launch_pulse(self.edges_ho[e], col_ho[e])
            for k in range(10):
                cv.itemconfigure(self.nodes_out[k], fill=signed_color(d.z2[k] * t, scale_z2))
            self.lbl_ops.configure(text=f"a·w multiplications: {int(mult2 * t):>6,} / {mult2:,}    "
                                        f"biases added: {int(10 * t):>2} / 10")
            if f % 2 == 0 and lines:
                self._log(*lines.pop(0))
            self._move_pulses()
            yield 32
        while lines:
            self._log(*lines.pop(0))
            yield 20
        self._clear_pulses()

        # 5. Softmax
        self._phase("5/5 · Softmax: P(k) = e^z_k / Σ e^z  →  probabilities from 0 to 9")
        order = np.argsort(-d.p)
        F = 40
        for f in range(F):
            t = ease((f + 1) / F)
            for k, (_, y) in enumerate(self.pos_out):
                v = d.p[k] * t
                cv.coords(self.bars[k], self.bar_x, y - 7, self.bar_x + self.bar_w * v, y + 7)
                cv.itemconfigure(self.pcts[k], text=f"{v * 100:6.2f} %")
                cv.itemconfigure(self.nodes_out[k], fill=mix(NODE_OFF, POS, 0.15 + 0.85 * v))
            heat2 *= 0.85
            self._paint_edges(self.edges_ho, self.last_ho, heat2, col_ho, str_ho)
            yield 30

        g = d.pred
        cv.itemconfigure(self.rings[g], state="normal")
        cv.itemconfigure(self.bars[g], fill=WINNER)
        cv.itemconfigure(self.pcts[g], fill=WINNER)
        cv.itemconfigure(self.nodes_out[g], fill=mix(NODE_OFF, WINNER, 0.85))
        push = np.array([contrib2[e] if b == g else 0.0 for e, (_, a, b, *_r) in enumerate(self.edges_ho)])
        mxg = np.abs(push).max() or 1.0
        self._paint_edges(self.edges_ho, self.last_ho, np.abs(push) / mxg,
                          [WINNER if v > 0 else NEG for v in push], np.ones(len(push)))
        self._paint_edges(self.edges_ih, self.last_ih, np.full(len(self.edges_ih), 0.35), col_ih, str_ih)
        for k in order[:3]:
            self._log(f"   P({k}) = {d.p[k] * 100:6.2f} %", "ok" if k == g else None)
        self._log(f"✔ The network predicts a {g} with {d.p[g] * 100:.2f} % confidence", "ok")
        self.lbl_phase.configure(text=f"The network thinks it is a {g}")
        self.lbl_ops.configure(text=f"total: {mult1 + mult2:,} multiplications · {H + 10} biases · "
                                    f"ReLU on {H} neurons · softmax on 10")
        self.lbl_pred.configure(text=str(g))
        second = order[1]
        self.lbl_conf.configure(text=f"Confidence: {d.p[g] * 100:.2f} %\n"
                                     f"2nd choice: {second} ({d.p[second] * 100:.2f} %)")

    def _layer1_text(self, d, w1, b1):
        lines = []
        active = np.flatnonzero(d.x > 0)
        positive = [j for j in d.idx_hid if d.z1[j] > 0][:2]
        negative = [j for j in d.idx_hid if d.z1[j] <= 0][:1]
        for j in positive + negative:
            lines.append((f"── hidden neuron h[{j}]: z = Σ x[i]·w1[i,{j}] + b1[{j}]", "h"))
            terms = np.sort(self.rng.choice(active, min(3, len(active)), replace=False))
            for i in terms:
                lines.append((f"   x[{i:3d}]={d.x[i]:.2f} · w1[{i:3d},{j:3d}]={w1[i, j]:+.4f}"
                              f"  → {d.x[i] * w1[i, j]:+.4f}", None))
            lines.append((f"   … + {784 - len(terms)} more products", "dim"))
            lines.append((f"   Σ = {d.z1[j] - b1[j]:+.4f}  + b1[{j}] = {b1[j]:+.4f}  →  z = {d.z1[j]:+.4f}", None))
        return lines

    def _layer2_text(self, d, w2, b2):
        lines = []
        g = d.pred
        lines.append((f"── output neuron “{g}”: z = Σ a1[j]·w2[j,{g}] + b2[{g}]", "h"))
        push = d.a1 * w2[:, g]
        for j in np.argsort(-np.abs(push))[:3]:
            lines.append((f"   a1[{j:3d}]={d.a1[j]:.3f} · w2[{j:3d},{g}]={w2[j, g]:+.4f}  → {push[j]:+.4f}", None))
        lines.append((f"   … + {self.hidden - 3} more products", "dim"))
        for k in range(10):
            lines.append((f"   z[{k}] = {d.z2[k] - b2[k]:+8.4f}  + b2[{k}] {b2[k]:+.4f}  =  {d.z2[k]:+8.4f}", None))
        return lines


def launch(net, train_fn=None):
    """Opens the interface with your network. train_fn(X, y) is called by the "Train network" button."""
    root = tk.Tk()
    App(root, net, train_fn)
    root.mainloop()


def collect_samples():
    """Opens a drawing window to draw and label digits. Returns (X [N, 784] float32, y [N] int) when closed."""
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.finish)
    root.mainloop()
    return app.get_samples()
