import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import ImageTk

from project import open_image, validate_ordinal


class PairDialog(simpledialog.Dialog):
    def __init__(self, parent, first, second):
        self.first = first
        self.second = second
        super().__init__(parent, title="Which object is closer?")

    def body(self, frame):
        self.choice = tk.StringVar()
        for value, label in (("a", f"A: {self.first}"), ("b", f"B: {self.second}"),
                             ("unknown", "Cannot determine")):
            ttk.Radiobutton(frame, text=label, value=value, variable=self.choice).pack(anchor="w")
        ttk.Label(frame, text="Evidence, such as occlusion or an alternate viewpoint").pack(
            anchor="w", pady=(10, 2)
        )
        self.evidence = ttk.Entry(frame, width=55)
        self.evidence.pack(fill="x")
        return self.evidence

    def validate(self):
        choice = self.choice.get()
        if not choice or (choice != "unknown" and not self.evidence.get().strip()):
            messagebox.showerror("Incomplete pair", "Choose an answer and explain decided pairs.", parent=self)
            return False
        return True

    def apply(self):
        nearer = {"a": self.first, "b": self.second, "unknown": None}[self.choice.get()]
        self.result = {
            "a": self.first, "b": self.second, "nearer": nearer,
            "evidence": self.evidence.get().strip(),
        }


class Annotator:
    def __init__(self, window, manifest, measured=False):
        self.window = window
        self.manifest = manifest.resolve()
        self.measured = measured
        self.active_pair = {}
        self.image_path = None
        self.objects = []
        self.start = None
        self.preview = None
        self.scene = tk.StringVar()
        self.split = tk.StringVar(value="train")
        self.status = tk.StringVar(value="Open a photo, then drag boxes over the visible objects.")
        window.title("Relative Depth Annotation")
        toolbar = ttk.Frame(window, padding=10)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open photo", command=self.load).pack(side="left", padx=4)
        ttk.Label(toolbar, text="Scene ID").pack(side="left", padx=4)
        ttk.Entry(toolbar, textvariable=self.scene, width=17).pack(side="left", padx=4)
        ttk.Combobox(toolbar, textvariable=self.split, values=("train", "validation", "test"),
                     state="readonly", width=12).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Undo box", command=self.undo).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Save photo", command=self.save).pack(side="left", padx=4)
        self.canvas = tk.Canvas(window, width=900, height=610, background="#262d36",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        ttk.Label(window, textvariable=self.status, padding=9).pack(fill="x")
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)

    def load(self):
        if self.objects and not messagebox.askyesno("Open photo", "Discard the unsaved boxes?"):
            return
        filename = filedialog.askopenfilename(filetypes=[
            ("Photos", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*"),
        ])
        if not filename:
            return
        try:
            full_image = open_image(filename)
        except OSError as error:
            messagebox.showerror("Could not open the photo", str(error))
            return
        self.image_path = Path(filename).resolve()
        self.original_size = full_image.size
        full_image.thumbnail((900, 610))
        self.photo = ImageTk.PhotoImage(full_image)
        self.shown_size = full_image.size
        self.objects.clear()
        self.redraw()
        self.status.set(f"{self.image_path.name} | Draw object boxes, then click Save photo.")

    def redraw(self):
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        width, height = self.original_size
        shown_w, shown_h = self.shown_size
        for obj in self.objects:
            if self.active_pair and obj["id"] not in self.active_pair:
                continue
            x1, y1, x2, y2 = obj["box"]
            box = (x1 * shown_w / width, y1 * shown_h / height,
                   x2 * shown_w / width, y2 * shown_h / height)
            label = self.active_pair.get(obj["id"])
            color = {"A": "#7bc9ff", "B": "#ffc57a"}.get(label, "#58efca")
            name = f"{label}: {obj['id']}" if label else obj["id"]
            if self.measured:
                name += f" ({obj['distance_cm']:g} cm)"
            self.canvas.create_rectangle(*box, outline=color, width=2)
            self.canvas.create_text(box[0] + 3, box[1] + 3, anchor="nw", fill="white",
                                    text=name)

    def press(self, event):
        if self.image_path is None:
            return
        if 0 <= event.x < self.shown_size[0] and 0 <= event.y < self.shown_size[1]:
            self.start = (event.x, event.y)
            self.preview = self.canvas.create_rectangle(*self.start, *self.start,
                                                         outline="#ffd852", width=2)

    def move(self, event):
        if self.start is not None:
            self.canvas.coords(self.preview, *self.start, event.x, event.y)

    def release(self, event):
        if self.start is None:
            return
        shown_w, shown_h = self.shown_size
        width, height = self.original_size
        left, right = sorted((self.start[0], min(max(event.x, 0), shown_w)))
        top, bottom = sorted((self.start[1], min(max(event.y, 0), shown_h)))
        self.start = None
        self.canvas.delete(self.preview)
        if right - left < 3 or bottom - top < 3:
            return
        name = simpledialog.askstring("Object", "Enter a unique object ID or short name.",
                                      parent=self.window)
        if not name or not name.strip():
            return
        name = name.strip()
        if any(obj["id"] == name for obj in self.objects):
            messagebox.showerror("Duplicate ID", "Use a different name for each object.")
            return
        box = [round(left * width / shown_w), round(top * height / shown_h),
               round(right * width / shown_w), round(bottom * height / shown_h)]
        item = {"id": name, "box": box}
        if self.measured:
            distance = simpledialog.askfloat("Distance", "Enter the measured depth in centimeters.",
                                             minvalue=0.01, parent=self.window)
            if distance is None or not math.isfinite(distance):
                return
            item["distance_cm"] = distance
        self.objects.append(item)
        self.redraw()

    def undo(self):
        if self.objects:
            self.objects.pop()
            self.redraw()

    def label_pairs(self):
        pairs = []
        try:
            for first, second in combinations((obj["id"] for obj in self.objects), 2):
                self.active_pair = {first: "A", second: "B"}
                self.redraw()
                result = PairDialog(self.window, first, second).result
                if result is None:
                    return None
                pairs.append(result)
        finally:
            self.active_pair = {}
            self.redraw()
        return pairs

    def save(self):
        scene = self.scene.get().strip()
        if not scene or len(self.objects) < 2:
            messagebox.showerror("Incomplete annotation", "Enter a scene ID and add two or more boxes.")
            return
        try:
            previous = self.manifest.read_text(encoding="utf-8-sig") if self.manifest.exists() else ""
            records = [json.loads(line) for line in previous.splitlines() if line.strip()]
            for record in records:
                if (self.manifest.parent / record["image"]).resolve() == self.image_path:
                    messagebox.showerror("Already saved", "This photo is already in the manifest.")
                    return
                if record["scene"] == scene and record["split"] != self.split.get():
                    messagebox.showerror("Split mismatch", "Use the existing split for this scene.")
                    return
            try:
                image = Path(os.path.relpath(self.image_path, self.manifest.parent)).as_posix()
            except ValueError:
                image = self.image_path.as_posix()
            record = {"image": image, "scene": scene, "split": self.split.get(), "objects": self.objects}
            if not self.measured:
                source = simpledialog.askstring("Photo source", "Paste the original photo page URL.",
                                                parent=self.window)
                if not source:
                    return
                pairs = self.label_pairs()
                if pairs is None:
                    return
                record.update(source_url=source.strip(), pairs=pairs)
                validate_ordinal(record, {obj["id"] for obj in self.objects})
            self.manifest.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.manifest.with_suffix(self.manifest.suffix + ".tmp")
            temporary.write_text(previous.rstrip() + ("\n" if previous.strip() else "")
                                 + json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(self.manifest)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save", str(error))
            return
        self.objects.clear()
        self.redraw()
        self.status.set(f"Saved {self.image_path.name}. Open the next photo.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotate photos into a JSON Lines manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--measured", action="store_true", help="Enter measured distances per object.")
    args = parser.parse_args()
    window = tk.Tk()
    Annotator(window, args.manifest, measured=args.measured)
    window.mainloop()
