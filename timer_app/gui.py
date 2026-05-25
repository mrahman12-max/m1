"""Tkinter GUI front-end for the timer."""

from __future__ import annotations

import platform
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .core import Mode, State, Timer, format_time, parse_time

UPDATE_MS = 50  # ~20 fps display refresh
FLASH_FRAMES = 30
DEFAULT_DURATION = 300  # 5 minutes


class TimerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.timer = Timer(mode=Mode.COUNTDOWN, duration_seconds=DEFAULT_DURATION)
        self._flash_count = 0
        self._build_ui()
        self._bind_keys()
        self._refresh()
        self._tick_loop()

    # -- UI construction --

    def _build_ui(self) -> None:
        self.root.title("Timer")
        self.root.geometry("440x300")
        self.root.minsize(400, 280)

        style = ttk.Style()
        for theme in ("vista", "clam", "default"):
            if theme in style.theme_names():
                try:
                    style.theme_use(theme)
                    break
                except tk.TclError:
                    continue
        style.configure("Big.TButton", font=("Segoe UI", 11), padding=8)

        # Mode selector
        mode_frame = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        mode_frame.pack(fill="x")
        ttk.Label(mode_frame, text="Mode:").pack(side="left")
        self.mode_var = tk.StringVar(value="Countdown")
        for label in ("Countdown", "Stopwatch"):
            ttk.Radiobutton(
                mode_frame,
                text=label,
                variable=self.mode_var,
                value=label,
                command=self._on_mode_change,
            ).pack(side="left", padx=6)

        # Large digital display
        self._display_bg_default = "#f4f6f8"
        self.time_label = tk.Label(
            self.root,
            text=format_time(DEFAULT_DURATION),
            font=("Consolas", 46, "bold"),
            fg="#1f2937",
            bg=self._display_bg_default,
            pady=14,
        )
        self.time_label.pack(fill="x", padx=12, pady=(6, 8))

        # Duration entry (countdown only)
        self.entry_frame = ttk.Frame(self.root, padding=(12, 0, 12, 4))
        self.entry_frame.pack(fill="x")
        ttk.Label(self.entry_frame, text="Set time:").pack(side="left")
        self.entry = ttk.Entry(self.entry_frame, width=12)
        self.entry.insert(0, "05:00")
        self.entry.pack(side="left", padx=(6, 4))
        ttk.Button(self.entry_frame, text="Apply", command=self._on_set).pack(side="left")
        ttk.Label(
            self.entry_frame, text="(HH:MM:SS, MM:SS, or SS)", foreground="#6b7280"
        ).pack(side="left", padx=8)
        self.entry.bind("<Return>", lambda e: self._on_set())

        # Control buttons
        btn_frame = ttk.Frame(self.root, padding=(12, 6, 12, 6))
        btn_frame.pack(fill="x")
        self.start_btn = ttk.Button(
            btn_frame, text="Start", style="Big.TButton", command=self._on_start_pause
        )
        self.start_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.reset_btn = ttk.Button(
            btn_frame, text="Reset", style="Big.TButton", command=self._on_reset
        )
        self.reset_btn.pack(side="left", expand=True, fill="x", padx=3)

        # Status bar
        self.status = ttk.Label(
            self.root,
            text="",
            anchor="w",
            padding=(12, 4),
            foreground="#374151",
        )
        self.status.pack(fill="x", side="bottom")

    def _bind_keys(self) -> None:
        self.root.bind("<space>", self._space_pressed)
        self.root.bind("<Return>", lambda e: self._on_start_pause())
        self.root.bind("r", lambda e: self._on_reset())
        self.root.bind("R", lambda e: self._on_reset())

    # -- Event handlers --

    def _space_pressed(self, event: tk.Event) -> str | None:
        # Don't hijack space if the user is typing in the entry.
        if event.widget is self.entry:
            return None
        self._on_start_pause()
        return "break"

    def _on_mode_change(self) -> None:
        mode = Mode.COUNTDOWN if self.mode_var.get() == "Countdown" else Mode.STOPWATCH
        self.timer.set_mode(mode)
        self._flash_count = 0
        self.time_label.configure(bg=self._display_bg_default)
        if mode == Mode.COUNTDOWN:
            if not self.entry_frame.winfo_ismapped():
                self.entry_frame.pack(
                    fill="x", padx=0, after=self.time_label, before=self.start_btn.master
                )
        else:
            self.entry_frame.pack_forget()
        self._refresh()

    def _on_set(self) -> None:
        try:
            seconds = parse_time(self.entry.get())
        except ValueError as e:
            messagebox.showerror("Invalid time", str(e))
            return
        if seconds <= 0:
            messagebox.showerror("Invalid time", "Duration must be greater than zero.")
            return
        self.timer.reset()
        self.timer.set_duration(seconds)
        self._flash_count = 0
        self.time_label.configure(bg=self._display_bg_default)
        self._refresh()

    def _on_start_pause(self) -> None:
        if self.timer.state == State.RUNNING:
            self.timer.pause()
        elif self.timer.state == State.FINISHED:
            self.timer.reset()
            self.timer.start()
        else:
            if self.timer.mode == Mode.COUNTDOWN and self.timer.duration <= 0:
                messagebox.showinfo("Set a time", "Enter a duration first.")
                return
            self.timer.start()
        self._flash_count = 0
        self.time_label.configure(bg=self._display_bg_default)
        self._refresh()

    def _on_reset(self) -> None:
        self.timer.reset()
        self._flash_count = 0
        self.time_label.configure(bg=self._display_bg_default)
        self._refresh()

    # -- Update loop --

    def _refresh(self) -> None:
        self.time_label.configure(text=format_time(self.timer.display_seconds))
        state_text = {
            State.IDLE: "Idle",
            State.RUNNING: "Running",
            State.PAUSED: "Paused",
            State.FINISHED: "Finished!",
        }[self.timer.state]
        self.status.configure(
            text=f"{state_text}   ·   Space: start/pause   ·   R: reset"
        )
        if self.timer.state == State.RUNNING:
            self.start_btn.configure(text="Pause")
        elif self.timer.state == State.PAUSED:
            self.start_btn.configure(text="Resume")
        elif self.timer.state == State.FINISHED:
            self.start_btn.configure(text="Restart")
        else:
            self.start_btn.configure(text="Start")

    def _tick_loop(self) -> None:
        just_finished = self.timer.tick()
        self._refresh()
        if just_finished:
            self._alarm()
        if self._flash_count > 0:
            self._flash_count -= 1
            self.time_label.configure(
                bg="#fee2e2" if self._flash_count % 2 == 0 else self._display_bg_default
            )
            if self._flash_count == 0:
                self.time_label.configure(bg=self._display_bg_default)
        self.root.after(UPDATE_MS, self._tick_loop)

    def _alarm(self) -> None:
        self._flash_count = FLASH_FRAMES
        if platform.system() == "Windows":
            # winsound.Beep blocks, so run it off the UI thread.
            threading.Thread(target=self._play_sound_windows, daemon=True).start()
        else:
            try:
                self.root.bell()
            except Exception:
                pass

    @staticmethod
    def _play_sound_windows() -> None:
        try:
            import winsound

            for freq in (880, 1100, 1320):
                winsound.Beep(freq, 180)
        except Exception:
            pass


def main() -> None:
    root = tk.Tk()
    TimerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
