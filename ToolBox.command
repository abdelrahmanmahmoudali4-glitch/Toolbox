#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python3
import tkinter as tk
from tkinter import filedialog, ttk, messagebox, simpledialog  # save & open file, modern_Tools, massege window, input window
from PIL import Image, ImageOps, ImageTk, ImageFilter, ImageEnhance  
import numpy as np
import math
import random
import os
import pytesseract  # OCR
import cv2  # (Canny & Frequency Domain)
import heapq  # Huffman
import pickle 
import collections

# --- 🛠️ مكتبات معالجة العربي (مطلوبة لظهور العربي بشكل صحيح) ---
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_ARABIC_SUPPORT = True
except ImportError:
    HAS_ARABIC_SUPPORT = False
    print("Warning: 'arabic-reshaper' or 'python-bidi' not installed. Arabic text might look disjointed in GUI.")

# --- 🌳 Huffman Node Class ---
class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left = None
        self.right = None

    # للمقارنة بين العقد في الـ Heap
    def __lt__(self, other):
        return self.freq < other.freq

# --- 💡 ToolTip Class (Smart Positioning) ---
class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        self.widget.bind("<Enter>", self.show_tip)
        self.widget.bind("<Leave>", self.hide_tip)

    def show_tip(self, event=None):
        if self.tip_window or not self.text:
            return
        
        x, y, cx, cy = self.widget.bbox("insert")
        x = x + self.widget.winfo_rootx() 
        y = y + self.widget.winfo_rooty() + 35
        
        screen_width = self.widget.winfo_screenwidth()
        if x > (screen_width * 0.75):
            x = x - 80 
        else:
            x = x + 20 

        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background="#ffffe0", fg="#000000", relief=tk.SOLID, borderwidth=1,
                         font=("Segoe UI", "8", "normal"), padx=3, pady=1)
        label.pack()

    def hide_tip(self, event=None):
        tw = self.tip_window
        self.tip_window = None
        if tw:
            tw.destroy()

# --- 🎨 Theme Configuration ---
LIGHT_THEME = {
    "APP_BG": "#e9f2f5",
    "CANVAS_BG": "#ecf0f1",
    "GLASS_FRAME_BG": "#ffffff",
    "GLASS_BORDER_COLOR": "#d5dce0",
    "HEADER_BG": "#f5f8fa",
    "TEXT_COLOR": "#34495e",
    "BLACK_TEXT_COLOR": "#000000",
    "ACCENT_BLUE": "#3498db",
    "ACCENT_GREEN": "#2ecc71",
    "ACCENT_RED": "#e74c3c",
    "ACCENT_PURPLE": "#9b59b6",
    "BUTTON_HOVER_BG": "#e0e6ec",
    "SEPARATOR_COLOR": "#d5dce0",
    "BUTTON_BG_NORMAL_DARK": "#f5f8fa",
    "BUTTON_FG_NORMAL_DARK": "#34495e",
    "GRID_COLOR": "#d0d0d0",
    "HIST_FILL": "#aed6f1",
    "HIST_OUTLINE": "#3498db"
}

DARK_THEME = {
    "APP_BG": "#2e3440",
    "CANVAS_BG": "#3b4252",
    "GLASS_FRAME_BG": "#4c566a",
    "GLASS_BORDER_COLOR": "#5e6678",
    "HEADER_BG": "#434c5e",
    "WIDGET_FG": "#eceff4",
    "WIDGET_BG": "#4c566a",
    "BUTTON_BG_NORMAL_DARK": "#434c5e",
    "BUTTON_FG_NORMAL_DARK": "#000000",
    "TEXT_COLOR": "#eceff4",
    "BLACK_TEXT_COLOR": "#000000",
    "ACCENT_BLUE": "#88c0d0",
    "ACCENT_GREEN": "#a3be8c",
    "ACCENT_RED": "#bf616a",
    "ACCENT_PURPLE": "#b48ead",
    "BUTTON_HOVER_BG": "#3b4252",
    "SEPARATOR_COLOR": "#5e6678",
    "DARK_BUTTON_BG": "#434345",
    "GRID_COLOR": "#505050",
    "HIST_FILL": "#5e81ac",
    "HIST_OUTLINE": "#88c0d0"
}

class ImageProcessorToolbox:
    def __init__(self, root):
        self.root = root
        self.root.geometry("1300x850")
        self.root.title("Image Processing Toolbox")
        
        self.current_theme = LIGHT_THEME
        self.is_dark_mode = False
        self.is_full_view = False 
        
        self.root.config(bg=self.current_theme["APP_BG"])
        self.file_path = None
        self.original_image = None
        self.display_image = None
        self.canvas_image = None
        self.original_canvas_image = None
        
        self.history = [] 
        self.redo_stack = [] 
        
        self.enhancement_history_list = []
        self.geometric_history_list = []
        self.restoration_history_list = [] 
        self.frequency_history_list = [] 
        
        # UI Elements
        self.btn_save = None
        self.btn_compress = None 
        self.btn_reset = None
        self.btn_grayscale = None
        self.btn_ocr = None
        self.btn_salt_pepper = None 
        self.btn_help = None
        self.btn_mode = None
        self.btn_fullscreen = None 
        self.btn_crop = None
        
        self.action_bar_frame = None
        self.control_frame = None 
        self.original_image_frame = None 
        self.original_image_label = None 

        self.is_cropping = False
        self.crop_start_x = 0
        self.crop_start_y = 0
        self.crop_rect_id = None
        
        self.displayed_img_x = 0
        self.displayed_img_y = 0
        self.displayed_img_w = 0
        self.displayed_img_h = 0
        self.img_scale_ratio = 1.0

        self.setup_styles(self.current_theme)
        self.setup_ui()
        self.root.update_idletasks()
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        
        self.draw_histogram()
        
    def _get_button_colors(self, accent_color_key=None, is_accent_button=False):
        theme = self.current_theme
        
        if self.is_dark_mode:
            base_bg = theme["BUTTON_BG_NORMAL_DARK"]
            light_fg = theme["BUTTON_FG_NORMAL_DARK"]
            hover_bg = theme["BUTTON_HOVER_BG"]
            accent_color = theme[accent_color_key] if accent_color_key else light_fg

            if is_accent_button:
                return {
                    "bg": theme["HEADER_BG"],
                    "fg": theme["BUTTON_FG_NORMAL_DARK"],
                    "hover_bg": hover_bg,
                    "hover_fg": accent_color,
                    "active_bg": theme["HEADER_BG"],
                    "active_fg": theme["BUTTON_FG_NORMAL_DARK"]
                }
            else:
                return {
                    "bg": theme["GLASS_FRAME_BG"],
                    "fg": light_fg,
                    "hover_bg": hover_bg,
                    "hover_fg": accent_color,
                    "active_bg": theme["GLASS_FRAME_BG"],
                    "active_fg": accent_color
                }
        else:
            accent_color = theme[accent_color_key] if accent_color_key else theme["ACCENT_BLUE"]
            
            if is_accent_button:
                return {
                    "bg": accent_color,
                    "fg": theme["BLACK_TEXT_COLOR"],
                    "hover_bg": self.lighten_color(accent_color, 20),
                    "hover_fg": theme["BLACK_TEXT_COLOR"],
                    "active_bg": accent_color,
                    "active_fg": theme["BLACK_TEXT_COLOR"]
                }
            else:
                return {
                    "bg": theme["HEADER_BG"],
                    "fg": theme["TEXT_COLOR"],
                    "hover_bg": theme["BUTTON_HOVER_BG"],
                    "hover_fg": accent_color,
                    "active_bg": theme["HEADER_BG"],
                    "active_fg": accent_color
                }
    
    def _create_top_icon_label(self, parent, text, command, tooltip_text, hover_color_key="ACCENT_BLUE"):
        theme = self.current_theme
        bg_color = theme["CANVAS_BG"]
        fg_color = theme["TEXT_COLOR"]
        border_color = theme["GLASS_BORDER_COLOR"]
        
        border_frame = tk.Frame(parent, bg=border_color, padx=1, pady=1)
        border_frame.pack(side=tk.LEFT, padx=3, pady=0)

        lbl = tk.Label(border_frame, text=text, 
                          bg=bg_color, fg=fg_color,
                          font=("Segoe UI Emoji", 16), 
                          cursor="hand2",
                          padx=8, pady=4) 
        lbl.pack(fill="both", expand=True)
        
        def on_enter(e):
            lbl.config(fg=self.current_theme[hover_color_key])
            border_frame.config(bg=self.current_theme[hover_color_key])
            
        def on_leave(e):
            if hasattr(self, 'is_cropping') and self.is_cropping and lbl == self.btn_crop:
                 lbl.config(fg="#FFFFFF")
                 border_frame.config(bg=self.current_theme["ACCENT_PURPLE"])
            else:
                lbl.config(fg=self.current_theme["TEXT_COLOR"])
                border_frame.config(bg=self.current_theme["GLASS_BORDER_COLOR"]) 
            
        def on_click(e):
            command()

        lbl.bind("<Enter>", on_enter)
        lbl.bind("<Leave>", on_leave)
        lbl.bind("<Button-1>", on_click)
        
        ToolTip(lbl, tooltip_text)
        lbl.border_frame = border_frame
        return lbl

    def _create_section_style_button(self, parent, text, command, accent_color_key="ACCENT_BLUE", is_accent_button=False):
        theme = self.current_theme
        colors = self._get_button_colors(accent_color_key, is_accent_button=is_accent_button)
        
        highlight_thickness = 1
        highlight_bg = theme["GLASS_BORDER_COLOR"]
        outer_frame_bg = theme["GLASS_FRAME_BG"]
        font_size = 10
        pady_size = 5
        width_size = 0 

        if text in ["Undo", "Redo"]:
             outer_frame_bg = theme["GLASS_FRAME_BG"]

        outer_frame = tk.Frame(parent, bg=outer_frame_bg, bd=0, relief=tk.FLAT) 
        initial_bg = colors["bg"]
        initial_fg = colors["fg"]
        
        btn = tk.Button(outer_frame, text=text, command=command,
                        bg=initial_bg, fg=initial_fg,
                        font=("Segoe UI Symbol", font_size),
                        relief=tk.FLAT, bd=0, width=width_size,
                        activebackground=initial_bg, 
                        activeforeground=colors["hover_fg"], 
                        cursor="hand2",
                        highlightthickness=0)
        btn.pack(fill="both", ipady=pady_size, padx=0, pady=0, expand=True) 
        
        outer_frame.config(highlightbackground=highlight_bg, highlightthickness=highlight_thickness) 
        
        def on_enter(e):
            current_colors = self._get_button_colors(accent_color_key, is_accent_button=is_accent_button)
            btn.config(bg=current_colors["hover_bg"], fg=current_colors["hover_fg"])
        def on_leave(e):
            current_colors = self._get_button_colors(accent_color_key, is_accent_button=is_accent_button)
            btn.config(bg=current_colors["bg"], fg=current_colors["fg"])

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        
        return outer_frame, btn 
        
    def _create_accent_button(self, parent, text, command, accent_color_key="ACCENT_BLUE"):
        return self._create_section_style_button(parent, text, command, accent_color_key, is_accent_button=True)[0]
        
    def setup_styles(self, theme):
        self.style = ttk.Style()
        def T(key): return theme[key]
        if "MinimalistGlass" not in self.style.theme_names():
            self.style.theme_create("MinimalistGlass", parent="alt")
        self.style.theme_use("MinimalistGlass")
        
        self.style.configure(".", background=T("APP_BG"), foreground=T("TEXT_COLOR"), font=("Segoe UI", 10))
        self.style.configure("TFrame", background=T("APP_BG"))
        self.style.configure("TLabel", background=T("APP_BG"), foreground=T("TEXT_COLOR"))
        self.style.configure("TSeparator", background=T("SEPARATOR_COLOR"), relief="flat")
        
        self.style.configure("TCombobox",
                             selectbackground=T("GLASS_FRAME_BG"),
                             selectforeground=T("TEXT_COLOR"),
                             fieldbackground=T("GLASS_FRAME_BG"),
                             foreground=T("TEXT_COLOR"),
                             background=T("GLASS_FRAME_BG"),
                             bordercolor=T("GLASS_BORDER_COLOR"),
                             arrowsize=10, padding=(5, 5),
                             highlightcolor=T("GLASS_FRAME_BG"),
                             highlightbackground=T("GLASS_FRAME_BG"))
        
        self.style.map("TCombobox",
                             background=[("readonly", T("GLASS_FRAME_BG"))],
                             fieldbackground=[("readonly", T("GLASS_FRAME_BG"))],
                             foreground=[("readonly", T("TEXT_COLOR"))],
                             bordercolor=[("focus", T("GLASS_BORDER_COLOR")), ("!focus", T("GLASS_BORDER_COLOR"))])
                             
    def toggle_dark_mode(self):
        self.is_dark_mode = not self.is_dark_mode
        self.current_theme = DARK_THEME if self.is_dark_mode else LIGHT_THEME
        theme = self.current_theme
        
        self.setup_styles(theme)
        if self.btn_mode: self.btn_mode.config(text="🌞" if self.is_dark_mode else "🌙")

        self.root.config(bg=theme["APP_BG"])
        self.main_control_frame.config(bg=theme["GLASS_FRAME_BG"], highlightbackground=theme["GLASS_BORDER_COLOR"])
        self.inner_canvas.config(bg=theme["GLASS_FRAME_BG"])
        self.control_frame.config(bg=theme["GLASS_FRAME_BG"])
        self.canvas.config(bg=theme["CANVAS_BG"])
        self.histogram_canvas.config(bg=theme["CANVAS_BG"], highlightbackground=theme["GLASS_BORDER_COLOR"])
        
        if self.top_right_frame:
            self.top_right_frame.config(bg=theme["CANVAS_BG"]) 
            self.btn_group_right_frame.config(bg=theme["CANVAS_BG"])
        if self.top_left_frame:
            self.top_left_frame.config(bg=theme["CANVAS_BG"])
            self.btn_group_left_frame.config(bg=theme["CANVAS_BG"])
            
        top_buttons_data = [self.btn_save, self.btn_compress, self.btn_reset, self.btn_crop, self.btn_grayscale, self.btn_ocr, self.btn_salt_pepper, self.btn_help, self.btn_fullscreen, self.btn_mode]
        for lbl in top_buttons_data:
            if lbl:
                if lbl == self.btn_crop and self.is_cropping:
                     lbl.config(fg="#FFFFFF")
                     if hasattr(lbl, 'border_frame'):
                        lbl.border_frame.config(bg=theme["ACCENT_PURPLE"])
                else:
                    lbl.config(bg=theme["CANVAS_BG"], fg=theme["TEXT_COLOR"])
                    if hasattr(lbl, 'border_frame'):
                        lbl.border_frame.config(bg=theme["GLASS_BORDER_COLOR"])

        for widget in self.control_frame.winfo_children():
            if isinstance(widget, tk.Frame):
                if widget.winfo_name().startswith("section_header_frame"):
                    widget.winfo_children()[0].config(bg=theme["HEADER_BG"], fg=theme["TEXT_COLOR"])
                    widget.config(bg=theme["HEADER_BG"], highlightbackground=theme["GLASS_BORDER_COLOR"])
                
                if widget.winfo_name() == "action_bar_frame":
                    widget.config(bg=theme["GLASS_FRAME_BG"])
                    for sub_frame in widget.winfo_children():
                        sub_frame.config(highlightbackground=theme["GLASS_BORDER_COLOR"])
                        btn = sub_frame.winfo_children()[0]
                        btn_text = btn.cget('text')
                        if btn_text == "Undo": accent = "ACCENT_RED"
                        elif btn_text == "Redo": accent = "ACCENT_BLUE"
                        else: accent = "ACCENT_BLUE"
                        colors = self._get_button_colors(accent, is_accent_button=False)
                        btn.config(bg=colors["bg"], fg=colors["fg"], activebackground=colors["active_bg"], activeforeground=colors["active_fg"])

                elif len(widget.winfo_children()) == 1 and isinstance(widget.winfo_children()[0], tk.Button):
                    btn = widget.winfo_children()[0]
                    is_accent = (btn["command"] == self.add_image)
                    if btn.cget('text') == "Undo": accent = "ACCENT_RED"
                    else: accent = "ACCENT_BLUE"
                    colors = self._get_button_colors(accent, is_accent)
                    btn.config(bg=colors["bg"], fg=colors["fg"], activebackground=colors["active_bg"], activeforeground=colors["active_fg"])
                    widget.config(highlightbackground=theme["GLASS_BORDER_COLOR"])

                elif isinstance(widget, tk.Label):
                    if self.is_dark_mode: widget.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"])
                    else: widget.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"])
        
        if self.original_image_frame:
            self.original_image_frame.config(bg=theme["GLASS_FRAME_BG"], highlightbackground=theme["GLASS_BORDER_COLOR"])
            self.original_canvas.config(bg=theme["CANVAS_BG"], highlightbackground=theme["GLASS_BORDER_COLOR"])
        
        if self.original_image_label:
            if self.is_dark_mode: self.original_image_label.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"])
            else: self.original_image_label.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"])

        if self.is_dark_mode:
            self.dynamic_range_label.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"])
            self.average_label.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"]) 
            self.info_label.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"])
            self.memory_size_label.config(bg=theme["WIDGET_BG"], fg=theme["WIDGET_FG"]) 
        else:
            self.dynamic_range_label.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"])
            self.average_label.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"]) 
            self.info_label.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"])
            self.memory_size_label.config(bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"])

        self.redraw_image_on_canvas()
        self.draw_original_image()
        
    def setup_ui(self):
        theme = self.current_theme
        
        self.main_control_frame = tk.Frame(self.root, width=300, bg=theme["GLASS_FRAME_BG"], relief=tk.FLAT, bd=1, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1)
        self.main_control_frame.pack(side="left", fill="y", padx=10, pady=5)  
        self.main_control_frame.pack_propagate(False)
        
        scrollbar = ttk.Scrollbar(self.main_control_frame, orient=tk.VERTICAL)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.inner_canvas = tk.Canvas(self.main_control_frame, bg=theme["GLASS_FRAME_BG"], bd=0, highlightthickness=0)
        self.inner_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.inner_canvas.yview)
        self.inner_canvas.config(yscrollcommand=scrollbar.set)
        
        self.control_frame = tk.Frame(self.inner_canvas, bg=theme["GLASS_FRAME_BG"], padx=15, pady=15)
        self.inner_canvas.create_window((0, 0), window=self.control_frame, anchor="nw", width=285)
        
        self.control_frame.bind("<Configure>", lambda e: self.inner_canvas.configure(scrollregion=self.inner_canvas.bbox("all")))
        self.control_frame.bind_all("<MouseWheel>", lambda e: self.inner_canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.control_frame.grid_columnconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(self.root, bg=theme["CANVAS_BG"], highlightthickness=0)
        self.canvas.pack(side="right", fill="both", expand=True, padx=(0, 5), pady=5)
        
        self.top_left_frame = tk.Frame(self.canvas, bg=theme["CANVAS_BG"], bd=0) 
        self.top_left_frame.place(relx=0, rely=0, anchor="nw", x=10, y=10)
        
        self.btn_group_left_frame = tk.Frame(self.top_left_frame, bg=theme["CANVAS_BG"]) 
        self.btn_group_left_frame.pack(side=tk.LEFT, padx=0, pady=0)
        
        self.btn_save = self._create_top_icon_label(self.btn_group_left_frame, "💾", self.save_image, "Save Image", "ACCENT_GREEN")
        self.btn_compress = self._create_top_icon_label(self.btn_group_left_frame, "🗜️", self.open_compression_dialog, "Compress Image", "ACCENT_GREEN")
        self.btn_reset = self._create_top_icon_label(self.btn_group_left_frame, "🔄", self.reset_image, "Reset to Original", "ACCENT_RED")
        self.btn_crop = self._create_top_icon_label(self.btn_group_left_frame, "✂️", self.toggle_crop_mode, "Crop Selection", "ACCENT_PURPLE")
        self.btn_grayscale = self._create_top_icon_label(self.btn_group_left_frame, "⚫", self.apply_gray_scale, "Convert to Grayscale", "ACCENT_BLUE")
        
        self.top_right_frame = tk.Frame(self.canvas, bg=theme["CANVAS_BG"], bd=0) 
        self.top_right_frame.place(relx=1.0, rely=0, anchor="ne", x=-10, y=10)
        
        self.btn_group_right_frame = tk.Frame(self.top_right_frame, bg=theme["CANVAS_BG"]) 
        self.btn_group_right_frame.pack(side=tk.RIGHT, padx=0, pady=0)
        
        # 🆕 زر Salt & Pepper المنفصل
        self.btn_salt_pepper = self._create_top_icon_label(self.btn_group_right_frame, "🧂", self.apply_salt_and_pepper_noise_standalone, "Apply Salt & Pepper Noise", "ACCENT_RED")
        
        self.btn_ocr = self._create_top_icon_label(self.btn_group_right_frame, "📝", self.perform_ocr, "Extract Text (OCR)", "ACCENT_BLUE")
        self.btn_fullscreen = self._create_top_icon_label(self.btn_group_right_frame, "⛶", self.toggle_full_view, "Toggle Full View (Hide Original)", "ACCENT_BLUE")
        self.btn_help = self._create_top_icon_label(self.btn_group_right_frame, "❓", self.show_help_dialog, "Help & Info", "ACCENT_BLUE")
        
        initial_mode_text = "🌞" if self.is_dark_mode else "🌙"
        self.btn_mode = self._create_top_icon_label(self.btn_group_right_frame, initial_mode_text, self.toggle_dark_mode, "Toggle Dark/Light Mode", "ACCENT_BLUE")
        
        self.original_image_frame = tk.Frame(self.root, bg=theme["GLASS_FRAME_BG"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1)
        self.original_canvas = tk.Canvas(self.original_image_frame, width=250, height=250, bg=theme["CANVAS_BG"], highlightthickness=0)
        self.original_canvas.pack(padx=5, pady=5)
        self.original_image_label = tk.Label(self.original_image_frame, text="Original Image", bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 8))
        self.original_image_label.pack()
        self.original_image_frame.place(relx=1.0, rely=1.0, x=-20, y=-20, anchor="se")
        self.root.bind("<Configure>", self.on_window_resize, add="+")

        self.create_section(self.control_frame, "📂 Image Controls", theme["ACCENT_BLUE"])
        self._create_accent_button(self.control_frame, "Upload", self.add_image, "ACCENT_BLUE").pack(fill="x", pady=2)
        
        self.action_bar_frame = tk.Frame(self.control_frame, bg=theme["GLASS_FRAME_BG"], name="action_bar_frame") 
        self.action_bar_frame.pack(fill="x", pady=2)
        self.action_bar_frame.columnconfigure(0, weight=1)

        undo_frame, _ = self._create_section_style_button(self.action_bar_frame, "Undo", self.undo_last_action, "ACCENT_RED")
        undo_frame.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 2), pady=0)
        redo_frame, _ = self._create_section_style_button(self.action_bar_frame, "Redo", self.redo_last_action, "ACCENT_BLUE")
        redo_frame.pack(side=tk.LEFT, fill="x", expand=True, padx=(2, 0), pady=0)
        
        self.create_separator(self.control_frame)
        self.create_section(self.control_frame, "✨ Enhancement & Filters", theme["ACCENT_RED"])
        
        # --- 🆕 خيارات Enhancement المُحدّثة ---
        combined_filters = [
            "Negative", 
            "Log transformation", 
            "Inverse Log transformation", 
            "Power-law", 
            # "Thresholding (Global)" تم الحذف والنقل للداخل
            "Thresholding (Advanced)", 
            "Gray-level slicing", 
            "Contrast stretching", 
            "Histogram Equalization", 
            "Bit plane slicing (0-7)", 
            "Smoothing", 
            "Sharpening (Edges Detection)", 
            # "Sharpening (LoG)" تم الحذف والنقل للداخل
            "Contrast Adjustment",
        ]
        self.enhancement_combobox = self.create_combobox(self.control_frame, combined_filters, self.apply_enhancement_filter)
        
        self.create_separator(self.control_frame)
        
        # --- 🖼️ قسم Restoration & Denoising المُحدّث ---
        self.create_section(self.control_frame, "🖼️ Restoration & Denoising", theme["ACCENT_PURPLE"])
        restoration_filters = [
            "Median Filter", 
            "Gaussian Blur (Noise Reduction)", 
            "Max Filter", 
            "Min Filter",
            "Morphological Erosion", 
            "Morphological Dilation",
            "Morphological Opening", # 🆕 Added
            "Morphological Closing"  # 🆕 Added
        ]
        self.restoration_combobox = self.create_combobox(self.control_frame, restoration_filters, self.apply_restoration_filter) 
        
        self.create_separator(self.control_frame)
        self.create_section(self.control_frame, "📐 Geometric Operations", theme["ACCENT_BLUE"])
        geometric_filters = ["Translation", "Rotation", "Scaling", "Skewing", "Reflection X-axis", "Reflection Y-axis", "Reflection X & Y-axes"]
        self.geometric_combobox = self.create_combobox(self.control_frame, geometric_filters, self.apply_geometric_operation)
        
        # --- 🌊 Frequency Domain Section ---
        self.create_separator(self.control_frame)
        self.create_section(self.control_frame, "🌊 Frequency Domain", theme["ACCENT_GREEN"])
        frequency_filters = [
            "Ideal Low Pass Filter",
            "Ideal High Pass Filter",
            "Gaussian Low Pass Filter",
            "Gaussian High Pass Filter"
        ]
        self.frequency_combobox = self.create_combobox(self.control_frame, frequency_filters, self.apply_frequency_domain_filter)

        self.create_separator(self.control_frame)
        self.create_section(self.control_frame, "📊 Histogram & Info", theme["TEXT_COLOR"])
        self.histogram_canvas = tk.Canvas(self.control_frame, width=270, height=180, bg=theme["CANVAS_BG"], bd=0, relief=tk.FLAT, highlightthickness=1, highlightbackground=theme["GLASS_BORDER_COLOR"])
        self.histogram_canvas.pack(fill="x", pady=5, padx=5)
        
        self.dynamic_range_label = tk.Label(self.control_frame, text="Dynamic Range: N/A", bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Light", 9))
        self.dynamic_range_label.pack(fill="x", pady=(0, 2)) 

        self.average_label = tk.Label(self.control_frame, text="Average Intensity: N/A", bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Light", 9))
        self.average_label.pack(fill="x", pady=(0, 2))
        
        self.info_label = tk.Label(self.control_frame, text="Image Info: N/A", bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Light", 9))
        self.info_label.pack(fill="x", pady=(0, 2))

        self.memory_size_label = tk.Label(self.control_frame, text="Memory Size: N/A", bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Light", 9))
        self.memory_size_label.pack(fill="x", pady=(0, 10))
    
    def perform_ocr(self):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        try:
            custom_config = r'--oem 3'
            text = pytesseract.image_to_string(self.display_image, lang='ara+eng', config=custom_config)
            
            if not text.strip():
                messagebox.showinfo("OCR Result", "No text detected.")
                return

            raw_text = text
            display_text = text
            if HAS_ARABIC_SUPPORT:
                reshaped_text = arabic_reshaper.reshape(text)
                display_text = get_display(reshaped_text)

            top = tk.Toplevel(self.root)
            top.title("Extracted Text")
            top.geometry("600x500")
            theme = self.current_theme
            top.config(bg=theme["APP_BG"])
            
            frame_txt = tk.Frame(top, bg=theme["APP_BG"])
            frame_txt.pack(side="top", fill="both", expand=True, padx=10, pady=10)

            txt = tk.Text(frame_txt, font=("Segoe UI", 14), wrap="word", 
                          bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"],
                          bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1)
            
            scroll = tk.Scrollbar(frame_txt, command=txt.yview)
            txt.configure(yscrollcommand=scroll.set)
            
            txt.pack(side="left", fill="both", expand=True)
            scroll.pack(side="right", fill="y")
            
            txt.insert("1.0", display_text)

            def save_text_file():
                if not raw_text.strip():
                    messagebox.showwarning("Empty", "Nothing to save!")
                    return
                    
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".txt",
                    filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
                    title="Save OCR Result"
                )
                
                if file_path:
                    try:
                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(raw_text)
                        messagebox.showinfo("Success", f"File saved successfully!\n{file_path}")
                    except Exception as e:
                        messagebox.showerror("Save Error", f"Could not save file: {e}")

            btn_frame = tk.Frame(top, bg=theme["APP_BG"])
            btn_frame.pack(side="bottom", fill="x", padx=10, pady=10)
            
            save_btn = self.create_dialog_button(btn_frame, "💾 Save as Text File", save_text_file, "ACCENT_GREEN")
            save_btn.pack(fill="x")

        except Exception as e:
            messagebox.showerror("OCR Error", f"Is Tesseract installed?\nError: {e}")

    def on_window_resize(self, event):
        if not self.is_full_view and self.original_image_frame:
            self.original_image_frame.place(relx=1.0, rely=1.0, x=-20, y=-20, anchor="se")

    def toggle_full_view(self):
        self.is_full_view = not self.is_full_view
        if self.is_full_view:
            if self.original_image_frame: self.original_image_frame.place_forget()
            self.btn_fullscreen.config(text="╬") 
        else:
            if self.original_image_frame: self.original_image_frame.place(relx=1.0, rely=1.0, x=-20, y=-20, anchor="se")
            self.btn_fullscreen.config(text="⛶")
            
    def toggle_crop_mode(self, event=None):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        self.is_cropping = not self.is_cropping
        if self.is_cropping:
            self.canvas.config(cursor="crosshair")
            self.btn_crop.config(fg="#FFFFFF")
            self.btn_crop.border_frame.config(bg=self.current_theme["ACCENT_PURPLE"])
            self.canvas.bind("<ButtonPress-1>", self.on_crop_start)
            self.canvas.bind("<B1-Motion>", self.on_crop_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_crop_end)
            messagebox.showinfo("Crop Mode", "Crop Mode ON.\nDraw a rectangle on the image to crop it.\nClick the button again to cancel.")
        else:
            self.canvas.config(cursor="") 
            self.btn_crop.config(bg=self.current_theme["CANVAS_BG"], fg=self.current_theme["TEXT_COLOR"])
            self.btn_crop.border_frame.config(bg=self.current_theme["GLASS_BORDER_COLOR"])
            self.canvas.unbind("<ButtonPress-1>")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")
            if self.crop_rect_id:
                self.canvas.delete(self.crop_rect_id)
                self.crop_rect_id = None

    def on_crop_start(self, event):
        self.crop_start_x = self.canvas.canvasx(event.x)
        self.crop_start_y = self.canvas.canvasy(event.y)
        if self.crop_rect_id: self.canvas.delete(self.crop_rect_id)
        self.crop_rect_id = self.canvas.create_rectangle(self.crop_start_x, self.crop_start_y, self.crop_start_x, self.crop_start_y, outline=self.current_theme["ACCENT_RED"], width=2, dash=(4, 2))

    def on_crop_drag(self, event):
        cur_x = self.canvas.canvasx(event.x)
        cur_y = self.canvas.canvasy(event.y)
        self.canvas.coords(self.crop_rect_id, self.crop_start_x, self.crop_start_y, cur_x, cur_y)

    def on_crop_end(self, event):
        if not self.is_cropping: return
        cur_x = self.canvas.canvasx(event.x)
        cur_y = self.canvas.canvasy(event.y)
        x1 = min(self.crop_start_x, cur_x)
        y1 = min(self.crop_start_y, cur_y)
        x2 = max(self.crop_start_x, cur_x)
        y2 = max(self.crop_start_y, cur_y)

        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            self.canvas.delete(self.crop_rect_id)
            return

        rel_x1 = x1 - self.displayed_img_x
        rel_y1 = y1 - self.displayed_img_y
        rel_x2 = x2 - self.displayed_img_x
        rel_y2 = y2 - self.displayed_img_y

        real_x1 = int(rel_x1 / self.img_scale_ratio)
        real_y1 = int(rel_y1 / self.img_scale_ratio)
        real_x2 = int(rel_x2 / self.img_scale_ratio)
        real_y2 = int(rel_y2 / self.img_scale_ratio)

        w, h = self.display_image.size
        real_x1 = max(0, min(real_x1, w))
        real_y1 = max(0, min(real_y1, h))
        real_x2 = max(0, min(real_x2, w))
        real_y2 = max(0, min(real_y2, h))

        if real_x2 > real_x1 and real_y2 > real_y1:
            self.save_state()
            cropped_img = self.display_image.crop((real_x1, real_y1, real_x2, real_y2))
            self.display_image = cropped_img
            self.enhancement_history_list.append(f"Crop ({real_x2-real_x1}x{real_y2-real_y1})")
            self.redraw_image_on_canvas()
            self.update_comboboxes_ui()
            self.toggle_crop_mode() 
            messagebox.showinfo("Success", "Image Cropped Successfully!")
        else:
            messagebox.showwarning("Crop Error", "Selection is outside the image area.")
            self.canvas.delete(self.crop_rect_id)
        
    def create_section(self, parent, title, accent_color):
        theme = self.current_theme
        frame = tk.Frame(parent, bg=theme["HEADER_BG"], bd=0, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, name="section_header_frame_" + title.replace(' ', '').replace('?', '').lower())
        frame.pack(fill="x", pady=(5, 5)) 
        tk.Label(frame, text=title, bg=theme["HEADER_BG"], fg=theme["TEXT_COLOR"],
                                                 font=("Segoe UI Semibold", 11), padx=10, pady=5,
                                                 anchor="center", justify="center").pack(fill="x", expand=True)
        return frame
        
    def create_separator(self, parent):
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=10, padx=5)
        
    def create_combobox(self, parent, values, command):
        combobox = ttk.Combobox(parent, values=values, state="readonly", font=("Segoe UI", 10))
        combobox.set("Select operation")
        combobox.pack(fill="x", pady=5, padx=5)
        combobox.bind("<<ComboboxSelected>>", command)
        return combobox
        
    def lighten_color(self, hex_color, percent):
        hex_color = hex_color.lstrip('#')
        if len(hex_color) == 3: hex_color = ''.join([c*2 for c in hex_color])
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        new_rgb = [min(255, c + int(255 * percent / 100)) for c in rgb]
        return f"#{new_rgb[0]:02x}{new_rgb[1]:02x}{new_rgb[2]:02x}"
        
    def darken_color(self, hex_color, percent):
        hex_color = hex_color.lstrip('#')
        if len(hex_color) == 3: hex_color = ''.join([c*2 for c in hex_color])
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        new_rgb = [max(0, c - int(255 * percent / 100)) for c in rgb]
        return f"#{new_rgb[0]:02x}{new_rgb[1]:02x}{new_rgb[2]:02x}"

    def create_dialog_button(self, parent, text, command, accent_color_key="ACCENT_BLUE"):
        theme = self.current_theme
        accent_color = theme[accent_color_key]
        colors = self._get_button_colors(accent_color_key, is_accent_button=False)
        btn = tk.Button(parent, text=text, command=command,
                        bg=colors["bg"], fg=colors["fg"], font=("Segoe UI Semibold", 12), relief=tk.FLAT, bd=0,
                        activebackground=colors["active_bg"], activeforeground=colors["active_fg"], cursor="hand2")
        def on_enter(e):
            current_colors = self._get_button_colors(accent_color_key, is_accent_button=False)
            btn.config(bg=current_colors["hover_bg"], fg=current_colors["hover_fg"])
        def on_leave(e):
            current_colors = self._get_button_colors(accent_color_key, is_accent_button=False)
            btn.config(bg=colors["bg"], fg=colors["fg"])
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn
        
    def get_int_input(self, title, prompt, min_val=0, max_val=255, is_kernel_size=False):
        if is_kernel_size:
            while True:
                result = simpledialog.askinteger(title, prompt, parent=self.root, minvalue=min_val, maxvalue=max_val)
                if result is None: return None
                if result % 2 == 1: return result
                messagebox.showerror("Error", "Kernel size must be an odd integer.")
        else:
            return simpledialog.askinteger(title, prompt, parent=self.root, minvalue=min_val, maxvalue=max_val)
        
    def get_float_input(self, title, prompt, min_val=0.01, max_val=float('inf')):
        return simpledialog.askfloat(title, prompt, parent=self.root, minvalue=min_val, maxvalue=max_val)
        
    def get_rotation_angle(self):
        return simpledialog.askfloat("Rotation Angle", "Enter angle in degrees:", parent=self.root, minvalue=-360, maxvalue=360)
        
    def get_smoothing_mode_input(self):
        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title("Spatial Smoothing Configuration")
        dialog.geometry("400x320")
        dialog.transient(self.root)
        dialog.grab_set()
        result = {'mode': None, 'n': None}
        filter_types = ["Averaging Filter", "Gaussian Filter", "Pyramidal Filter", "Circular Filter", "Cone Filter"]
        mode_var = tk.StringVar(value=filter_types[0])
        type_frame = tk.Frame(dialog, bg=theme["APP_BG"])
        type_frame.pack(pady=10, padx=20, fill="x")
        tk.Label(type_frame, text="Select Smoothing Filter Type:", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 11)).pack(anchor='w', pady=(5, 5))
        for ft in filter_types:
            tk.Radiobutton(type_frame, text=ft, variable=mode_var, value=ft, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], selectcolor=theme["ACCENT_RED"], font=("Segoe UI", 10)).pack(anchor='w', padx=20)
        tk.Label(dialog, text="Matrix Size (N x N, odd integer >= 3):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 10)).pack(pady=(10, 5), padx=20, anchor='w')
        n_entry = tk.Entry(dialog, width=15, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        n_entry.insert(0, "3")
        n_entry.pack(pady=5)
        def on_apply():
            try:
                selected_mode = mode_var.get()
                n = int(n_entry.get())
                if n % 2 == 0 or n < 3:
                    messagebox.showerror("Error", "N must be an odd integer (>= 3).")
                    return
                result['mode'] = selected_mode
                result['n'] = n
                dialog.destroy()
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid odd integer for N.")
        control_button = self.create_dialog_button(dialog, "Apply Filter", on_apply, accent_color_key="ACCENT_GREEN")
        control_button.pack(pady=20, padx=20, fill="x")
        self.root.wait_window(dialog)
        return result
        
    def get_sharpening_mode_input(self):
        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title("Sharpening & Edge Mode Selection")
        dialog.geometry("350x250")
        dialog.transient(self.root)
        dialog.grab_set()
        result = {'mode': None}
        options = [
            ("Sharpening (PIL Default Filter)", "Sharpening"),
            ("Edge Detection (Sobel Filter)", "Sobel"),
            ("Edge Detection (Laplacian Filter)", "Laplacian"),
            ("Edge Detection (Canny)", "Canny"),
            ("Edge Detection (LoG)","LoG") # 🆕 LoG option
        ]
        mode_var = tk.StringVar(value=options[0][1])
        tk.Label(dialog, text="Select Sharpening/Edge Mode:", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 11)).pack(pady=(15, 5))
        for text, value in options:
            tk.Radiobutton(dialog, text=text, variable=mode_var, value=value, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], selectcolor=theme["ACCENT_RED"], font=("Segoe UI", 10)).pack(anchor='w', padx=40)
        def on_ok():
            result['mode'] = mode_var.get()
            dialog.destroy()
        self.create_dialog_button(dialog, "Apply Mode", on_ok, accent_color_key="ACCENT_RED").pack(pady=15, padx=20, fill="x")
        self.root.wait_window(dialog)
        return result
    
    # 🗑️ تم حذف Gaussian Noise
    def get_noise_params_input(self, noise_type):
        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title(f"{noise_type} Parameters")
        dialog.geometry("350x250")
        dialog.transient(self.root)
        dialog.grab_set()
        result = {'p1': None, 'p2': None}
        
        # 💡 بما أننا حذفنا Gaussian Noise، تبقى فقط S&P
        if noise_type == "Salt-and-Pepper Noise":
            label_text = "Noise Density (0.01 - 1.0, e.g., 0.05):"
            prompt_text_2 = "Salt/Pepper Ratio (0.0 - 1.0, e.g., 0.5)"
            default_val_1, default_val_2 = "0.05", "0.5"
            min_val_1, max_val_1 = 0.01, 1.0
            min_val_2, max_val_2 = 0.0, 1.0
        else: # في حالة تم استدعاء هذه الدالة لسبب آخر، نعيدها للوضع الافتراضي
            label_text = "Parameter 1:"
            prompt_text_2 = "Parameter 2:"
            default_val_1, default_val_2 = "0.0", "0.0"
            min_val_1, max_val_1 = -float('inf'), float('inf')
            min_val_2, max_val_2 = -float('inf'), float('inf')

        tk.Label(dialog, text=label_text, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 10)).pack(pady=(10,0))
        entry_1 = tk.Entry(dialog, width=15, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        entry_1.insert(0, default_val_1)
        entry_1.pack(pady=2)
        tk.Label(dialog, text=prompt_text_2, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 10)).pack(pady=(10,0))
        entry_2 = tk.Entry(dialog, width=15, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        entry_2.insert(0, default_val_2)
        entry_2.pack(pady=2)
        def on_ok():
            try:
                p1, p2 = float(entry_1.get()), float(entry_2.get())
                if not (min_val_1 <= p1 <= max_val_1) or not (min_val_2 <= p2 <= max_val_2):
                    messagebox.showerror("Error", f"Invalid value range.")
                    return
                result['p1'], result['p2'] = p1, p2
                dialog.destroy()
            except ValueError: messagebox.showerror("Error", "Please enter valid numerical values.")
        self.create_dialog_button(dialog, "Apply Noise", on_ok, accent_color_key="ACCENT_BLUE").pack(pady=15, padx=20, fill="x")
        self.root.wait_window(dialog)
        return result
        
    def get_slicing_mode_input(self):
        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title("Gray-level Slicing")
        dialog.geometry("350x280")
        dialog.transient(self.root)
        dialog.grab_set()
        result = {'r_min': None, 'r_max': None, 'mode': None}
        tk.Label(dialog, text="Min Value (A):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(pady=(10,0))
        r_min_entry = tk.Entry(dialog, width=15, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        r_min_entry.pack(pady=2)
        tk.Label(dialog, text="Max Value (B):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(pady=(5,0))
        r_max_entry = tk.Entry(dialog, width=15, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        r_max_entry.pack(pady=2)
        mode_var = tk.StringVar(value="Mode 1 (Set outside range to 0)")
        tk.Label(dialog, text="Outside Range Action:", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 10)).pack(pady=(10,5))
        tk.Radiobutton(dialog, text="Mode 1 (Set outside range to 0)", variable=mode_var, value="Mode 1", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], selectcolor=theme["ACCENT_BLUE"], activebackground=theme["APP_BG"], activeforeground=theme["ACCENT_BLUE"], font=("Segoe UI", 9)).pack(anchor='w', padx=40)
        tk.Radiobutton(dialog, text="Mode 2 (Keep outside range values 'r')", variable=mode_var, value="Mode 2", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], selectcolor=theme["ACCENT_BLUE"], activebackground=theme["APP_BG"], activeforeground=theme["ACCENT_BLUE"], font=("Segoe UI", 9)).pack(anchor='w', padx=40)
        def on_ok():
            try:
                r_min, r_max = int(r_min_entry.get()), int(r_max_entry.get())
                if not (0 <= r_min <= 255 and 0 <= r_max <= 255 and r_min <= r_max):
                    messagebox.showerror("Error", "Invalid range.")
                    return
                result['r_min'], result['r_max'], result['mode'] = r_min, r_max, mode_var.get()
                dialog.destroy()
            except ValueError: messagebox.showerror("Error", "Please enter valid integer values.")
        self.create_dialog_button(dialog, "Apply", on_ok, accent_color_key="ACCENT_BLUE").pack(pady=15, padx=20, fill="x")
        self.root.wait_window(dialog)
        return result
        
    def save_state(self):
        self.redo_stack = []
        if self.display_image: 
            state_snapshot = {
                "image": self.display_image.copy(),
                "enhancement": list(self.enhancement_history_list), 
                "geometric": list(self.geometric_history_list),        
                "restoration": list(self.restoration_history_list), # 🆕 تغيير من noise
                "frequency": list(self.frequency_history_list)
            }
            self.history.append(state_snapshot)
    
    def undo_last_action(self):
        if len(self.history) > 1:
            current_state = self.history.pop()
            self.redo_stack.append(current_state)
            prev_state = self.history[-1]
            self.restore_state_from_snapshot(prev_state)
            messagebox.showinfo("Undo", "Reverted to the previous state.")
        elif len(self.history) == 1 and self.original_image:
            self.reset_image()
            messagebox.showinfo("Undo", "Reverted to the original image.")
        else: messagebox.showwarning("Undo", "No previous actions to undo.")

    def redo_last_action(self):
        if self.redo_stack:
            next_state = self.redo_stack.pop()
            self.history.append(next_state)
            self.restore_state_from_snapshot(next_state)
            messagebox.showinfo("Redo", "Redid the last action.")
        else:
            messagebox.showwarning("Redo", "Nothing to redo.")

    def restore_state_from_snapshot(self, snapshot):
        self.display_image = snapshot["image"].copy()
        self.enhancement_history_list = list(snapshot["enhancement"])
        self.geometric_history_list = list(snapshot["geometric"])
        self.restoration_history_list = list(snapshot.get("restoration", [])) # 🆕 تغيير من noise
        self.frequency_history_list = list(snapshot.get("frequency", []))
        self.update_comboboxes_ui()
        self.redraw_image_on_canvas()

    def update_comboboxes_ui(self):
        if self.enhancement_history_list:
            text = ", ".join(self.enhancement_history_list[-4:])
            self.enhancement_combobox.set(text)
        else: self.enhancement_combobox.set("Select operation")
            
        if self.geometric_history_list:
            text = ", ".join(self.geometric_history_list[-4:])
            self.geometric_combobox.set(text)
        else: self.geometric_combobox.set("Select operation")
            
        if self.restoration_history_list: # 🆕 تغيير من noise
            text = ", ".join(self.restoration_history_list[-4:])
            self.restoration_combobox.set(text) # 🆕 تغيير من noise_combobox
        else: self.restoration_combobox.set("Select operation") # 🆕 تغيير من noise_combobox
        
        if self.frequency_history_list:
            text = ", ".join(self.frequency_history_list[-4:])
            self.frequency_combobox.set(text)
        else: self.frequency_combobox.set("Select operation")

    def add_image(self, event=None):
        # 🆕 تحديث دالة رفع الصورة لقبول ملفات .huff
        self.file_path = filedialog.askopenfilename(initialdir="/", title="Select Image File", filetypes=(("Image files (All)", "*.jpg *.jpeg *.png *.gif *.tif *.tiff *.bmp *.webp *.huff"), ("All files", "*.*")))
        if self.file_path:
            # التحقق إذا كان الملف مضغوط بصيغة Huffman الخاصة
            if self.file_path.endswith('.huff'):
                self.open_huffman_image(self.file_path)
            else:
                try:
                    temp_img = Image.open(self.file_path)
                    
                    # 🛠️ تصحيح مشكلة قراءة Grayscale: نستخدم 'L' للصور أحادية اللون و 'RGB' لغيرها
                    # 'L', 'LA', '1', 'P' modes are typically grayscale or palletized/binary which are converted to Grayscale (L).
                    if temp_img.mode in ['L', 'LA', '1', 'P']: 
                        self.original_image = temp_img.convert('L')
                    else: 
                        self.original_image = temp_img.convert('RGB')
                    
                    self.display_image = self.original_image.copy()
                    self.history = []
                    self.redo_stack = [] 
                    self.save_state()
                    self.redraw_image_on_canvas()
                    self.draw_original_image()
                except Exception as e: messagebox.showerror("Image Error", f"Error loading image: {e}")
            
    def save_image(self, event=None):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=(("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("TIFF files", "*.tif"), ("All files", "*.*")), title="Save Modified Image")
        if save_path:
            try:
                self.display_image.save(save_path)
                messagebox.showinfo("Success", f"Image successfully saved to: {save_path}")
            except Exception as e: messagebox.showerror("Save Error", f"Error saving image: {e}")
            
    def open_compression_dialog(self):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title("Compress Image")
        dialog.geometry("420x380")
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(dialog, text="Select Compression Type:", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], 
                  font=("Segoe UI Semibold", 11)).pack(pady=(15, 5), padx=20, anchor='w')

        comp_type_var = tk.StringVar(value="Lossy")
        options_frame = tk.Frame(dialog, bg=theme["APP_BG"])
        options_frame.pack(fill="both", expand=True, padx=20, pady=5)

        # --- Lossy Frame ---
        lossy_frame = tk.Frame(options_frame, bg=theme["APP_BG"])
        tk.Label(lossy_frame, text="Format: JPEG (Good for photos, no transparency)", 
                  bg=theme["APP_BG"], fg=theme["ACCENT_RED"], font=("Segoe UI", 9)).pack(anchor='w', pady=(5,5))
        tk.Label(lossy_frame, text="Quality (1-95):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(anchor='w')
        tk.Label(lossy_frame, text="(Lower = Smaller Size / Worse Quality)", bg=theme["APP_BG"], fg="gray", font=("Segoe UI", 8)).pack(anchor='w')
        
        quality_entry = tk.Entry(lossy_frame, width=20, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], 
                                 insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, 
                                 highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        quality_entry.insert(0, "85") 
        quality_entry.pack(anchor='w', pady=(5, 5), fill="x")

        # --- Lossless Frame ---
        lossless_frame = tk.Frame(options_frame, bg=theme["APP_BG"])
        tk.Label(lossless_frame, text="Format: PNG (Best for graphics, keeps transparency)", 
                  bg=theme["APP_BG"], fg=theme["ACCENT_GREEN"], font=("Segoe UI", 9)).pack(anchor='w', pady=(5,5))
        tk.Label(lossless_frame, text="Compression Level (0-9):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(anchor='w')
        tk.Label(lossless_frame, text="(9 = Max Compression / Slower)", bg=theme["APP_BG"], fg="gray", font=("Segoe UI", 8)).pack(anchor='w')

        level_entry = tk.Entry(lossless_frame, width=20, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], 
                               insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, 
                               highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        level_entry.insert(0, "6")
        level_entry.pack(anchor='w', pady=(5, 5), fill="x")

        # --- Huffman Frame ---
        huffman_frame = tk.Frame(options_frame, bg=theme["APP_BG"])
        tk.Label(huffman_frame, text="Custom Implementation: Huffman Coding", 
                  bg=theme["APP_BG"], fg=theme["ACCENT_PURPLE"], font=("Segoe UI", 9)).pack(anchor='w', pady=(5,5))
        tk.Label(huffman_frame, text="Saves raw pixel data compressed via Huffman algorithm.", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 9), wraplength=350, justify="left").pack(anchor='w')
        tk.Label(huffman_frame, text="ℹ️ Converts image to Grayscale first.", bg=theme["APP_BG"], fg="gray", font=("Segoe UI", 8)).pack(anchor='w')


        def update_view():
            selection = comp_type_var.get()
            lossy_frame.pack_forget()
            lossless_frame.pack_forget()
            huffman_frame.pack_forget()

            if selection == "Lossy":
                lossy_frame.pack(fill="x", pady=5)
            elif selection == "Lossless":
                lossless_frame.pack(fill="x", pady=5)
            elif selection == "Huffman":
                huffman_frame.pack(fill="x", pady=5)

        rb1 = tk.Radiobutton(dialog, text="Lossy Compression", variable=comp_type_var, value="Lossy", 
                             command=update_view, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], 
                             selectcolor=theme["ACCENT_BLUE"], font=("Segoe UI", 10))
        rb1.pack(anchor='w', padx=20)

        rb2 = tk.Radiobutton(dialog, text="Lossless Compression", variable=comp_type_var, value="Lossless", 
                             command=update_view, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], 
                             selectcolor=theme["ACCENT_BLUE"], font=("Segoe UI", 10))
        rb2.pack(anchor='w', padx=20)

        rb3 = tk.Radiobutton(dialog, text="Huffman Coding (Custom)", variable=comp_type_var, value="Huffman", 
                             command=update_view, bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], 
                             selectcolor=theme["ACCENT_BLUE"], font=("Segoe UI", 10))
        rb3.pack(anchor='w', padx=20)

        update_view()

        def perform_compression():
            mode = comp_type_var.get()
            
            if mode == "Huffman":
                 self.save_huffman_compressed(dialog)
                 return
            
            if mode == "Lossy":
                try:
                    qual = int(quality_entry.get())
                    if not (1 <= qual <= 95):
                        messagebox.showerror("Error", "Quality must be between 1 and 95.")
                        return
                    
                    file_path = filedialog.asksaveasfilename(defaultextension=".jpg", 
                                                             filetypes=[("JPEG", "*.jpg"), ("JPEG", "*.jpeg")],
                                                             title="Save Compressed (Lossy)")
                    if file_path:
                        img_to_save = self.display_image.copy()
                        if img_to_save.mode in ("RGBA", "P"):
                            img_to_save = img_to_save.convert("RGB")
                        
                        img_to_save.save(file_path, "JPEG", quality=qual, optimize=True)
                        messagebox.showinfo("Success", f"Saved Lossy Image!\nQuality: {qual}")
                        dialog.destroy()
                except ValueError:
                    messagebox.showerror("Error", "Please enter a valid integer for Quality.")

            else:
                try:
                    lvl = int(level_entry.get())
                    if not (0 <= lvl <= 9):
                        messagebox.showerror("Error", "Compression level must be between 0 and 9.")
                        return

                    file_path = filedialog.asksaveasfilename(defaultextension=".png", 
                                                             filetypes=[("PNG", "*.png")],
                                                             title="Save Compressed (Lossless)")
                    if file_path:
                        self.display_image.save(file_path, "PNG", compress_level=lvl)
                        messagebox.showinfo("Success", f"Saved Lossless Image!\nLevel: {lvl}")
                        dialog.destroy()
                except ValueError:
                    messagebox.showerror("Error", "Please enter a valid integer for Level.")

        btn_save_comp = self.create_dialog_button(dialog, "💾 Save Compressed File", perform_compression, "ACCENT_BLUE")
        btn_save_comp.pack(side="bottom", fill="x", padx=20, pady=20)

    # --- Huffman Logic Implementation ---
    def save_huffman_compressed(self, dialog_window):
        # 1. Prepare Image (Flatten Grayscale)
        if self.display_image.mode != 'L':
            img_gray = self.display_image.convert('L')
        else:
            img_gray = self.display_image
            
        img_array = np.array(img_gray)
        flat_pixels = img_array.flatten()
        
        # 2. Calculate Frequencies
        freq_dict = collections.Counter(flat_pixels)
        
        # 3. Build Priority Queue
        heap = [HuffmanNode(char, freq) for char, freq in freq_dict.items()]
        heapq.heapify(heap)
        
        # 4. Build Huffman Tree
        while len(heap) > 1:
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
            merged = HuffmanNode(None, node1.freq + node2.freq)
            merged.left = node1
            merged.right = node2
            heapq.heappush(heap, merged)
            
        root_node = heap[0] if heap else None
        
        # 5. Generate Codes
        codes = {}
        def generate_codes(node, current_code):
            if node is None: return
            if node.char is not None:
                codes[node.char] = current_code
                return
            generate_codes(node.left, current_code + "0")
            generate_codes(node.right, current_code + "1")
            
        generate_codes(root_node, "")
        
        # 6. Encode Data string
        encoded_bits = "".join([codes[pixel] for pixel in flat_pixels])
        
        # 7. Pad bits to make divisible by 8
        extra_padding = 8 - len(encoded_bits) % 8
        encoded_bits += "0" * extra_padding
        padded_info = "{0:08b}".format(extra_padding)
        encoded_bits = padded_info + encoded_bits
        
        # 8. Convert to Bytes
        b = bytearray()
        for i in range(0, len(encoded_bits), 8):
            byte = encoded_bits[i:i+8]
            b.append(int(byte, 2))
            
        # 9. Save to File
        file_path = filedialog.asksaveasfilename(defaultextension=".huff", 
                                                 filetypes=[("Huffman File", "*.huff"), ("All Files", "*.*")],
                                                 title="Save Huffman Compressed")
        
        if file_path:
            try:
                with open(file_path, 'wb') as f:
                    # Header: Width, Height, Freq Table (using pickle for simplicity of reconstruction)
                    header = {
                        "width": img_array.shape[1],
                        "height": img_array.shape[0],
                        "freq_dict": freq_dict # Storing frequency to rebuild tree is standard
                    }
                    pickle.dump(header, f)
                    f.write(b)
                
                # Stats Calculation
                original_size = flat_pixels.nbytes
                compressed_size = os.path.getsize(file_path)
                cr = original_size / compressed_size if compressed_size > 0 else 0
                
                messagebox.showinfo("Huffman Compression", 
                                    f"Success!\n\nOriginal Size: {original_size/1024:.2f} KB\nCompressed Size: {compressed_size/1024:.2f} KB\nRatio: {cr:.2f}:1")
                dialog_window.destroy()
                
            except Exception as e:
                messagebox.showerror("Huffman Error", f"Failed to save file: {e}")

    # 🆕 دالة لفتح ملفات .huff (جديدة كلياً)
    def open_huffman_image(self, file_path):
        try:
            with open(file_path, 'rb') as f:
                # 1. قراءة الهيدر باستخدام pickle
                header = pickle.load(f)
                width = header["width"]
                height = header["height"]
                freq_dict = header["freq_dict"]
                
                # 2. قراءة البيانات المضغوطة
                compressed_data = f.read()

            # 3. إعادة بناء شجرة هوفمان (نفس منطق الضغط)
            heap = [HuffmanNode(char, freq) for char, freq in freq_dict.items()]
            heapq.heapify(heap)

            while len(heap) > 1:
                node1 = heapq.heappop(heap)
                node2 = heapq.heappop(heap)
                merged = HuffmanNode(None, node1.freq + node2.freq)
                merged.left = node1
                merged.right = node2
                heapq.heappush(heap, merged)

            root_node = heap[0] if heap else None

            # 4. تحويل البايتات إلى سلسلة نصية من البتات (Bit String)
            # ملاحظة: هذه الطريقة قد تكون بطيئة مع الصور الكبيرة جداً في بايثون
            bit_string = ""
            for byte in compressed_data:
                bits = bin(byte)[2:].rjust(8, '0')
                bit_string += bits

            # 5. إزالة الحشو (Padding)
            padding_info = bit_string[:8]
            extra_padding = int(padding_info, 2)
            bit_string = bit_string[8:] 
            bit_string = bit_string[:-extra_padding]

            # 6. فك التشفير (Decoding)
            decoded_pixels = []
            current_node = root_node
            
            for bit in bit_string:
                if bit == '0':
                    current_node = current_node.left
                else:
                    current_node = current_node.right
                
                if current_node.char is not None:
                    decoded_pixels.append(current_node.char)
                    current_node = root_node

            # 7. تحويل البيكسلات إلى مصفوفة صورة
            img_array = np.array(decoded_pixels, dtype=np.uint8).reshape((height, width))
            
            # 8. عرض الصورة
            self.original_image = Image.fromarray(img_array).convert('L') # Huffman always saves as grayscale logic here
            self.display_image = self.original_image.copy()
            
            # Reset UI
            self.history = []
            self.redo_stack = [] 
            self.save_state()
            self.redraw_image_on_canvas()
            self.draw_original_image()
            
            messagebox.showinfo("Huffman Decompression", "Image loaded successfully from .huff file!")

        except Exception as e:
            messagebox.showerror("Decompression Error", f"Failed to open .huff file: {e}")

    def reset_image(self):
        if not self.original_image: return
        self.save_state()
        self.display_image = self.original_image.copy()
        self.enhancement_history_list = []
        self.geometric_history_list = []
        self.restoration_history_list = [] # 🆕 تغيير من noise_history_list
        self.frequency_history_list = []
        self.redraw_image_on_canvas()
        self.update_comboboxes_ui()
        self.draw_original_image()
        
    def create_filter_kernel(self, filter_type, n):
        center = n // 2
        kernel = np.zeros((n, n), dtype=np.float64)
        if filter_type == "Averaging Filter": kernel.fill(1.0 / (n * n))
        elif filter_type == "Gaussian Filter":
            sigma = n / 6.0
            for i in range(n):
                for j in range(n):
                    x, y = i - center, j - center
                    kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            kernel /= np.sum(kernel)
        elif filter_type == "Pyramidal Filter":
            for i in range(n):
                for j in range(n):
                    dist = abs(i - center) + abs(j - center)
                    kernel[i, j] = (n - 1) - dist
            kernel[kernel < 0] = 0
            kernel /= np.sum(kernel)
        elif filter_type == "Circular Filter":
            radius_sq = center**2
            for i in range(n):
                for j in range(n):
                    if (i - center)**2 + (j - center)**2 <= radius_sq: kernel[i, j] = 1
            if np.sum(kernel) > 0: kernel /= np.sum(kernel)
            else: return None
        elif filter_type == "Cone Filter":
            max_dist = math.sqrt(center**2 + center**2)
            for i in range(n):
                for j in range(n):
                    dist = math.sqrt((i - center)**2 + (j - center)**2)
                    kernel[i, j] = max(0, 1 - dist / max_dist)
            if np.sum(kernel) > 0: kernel /= np.sum(kernel)
            else: return None
        return kernel
        
    def apply_convolution(self, kernel, kernel_size, filter_type, n):
        if not self.display_image: return
        try:
            temp_image = self.display_image.copy()
            if temp_image.mode == 'L': temp_image = temp_image.convert('RGB')
            elif temp_image.mode != 'RGB': temp_image = temp_image.convert('RGB')
            img_array = np.array(temp_image, dtype=np.float64)
            output_array = np.zeros_like(img_array)
            H, W, C = img_array.shape
            pad_size = kernel_size // 2
            padded_array = np.pad(img_array, ((pad_size, pad_size), (pad_size, pad_size), (0, 0)), mode='edge')
            for i in range(H):
                for j in range(W):
                    for c in range(C):
                        roi = padded_array[i:i + kernel_size, j:j + kernel_size, c]
                        output_array[i, j, c] = np.sum(roi * kernel)
            output_array = np.clip(output_array, 0, 255).astype(np.uint8)
            if self.display_image.mode == 'L': self.display_image = Image.fromarray(output_array).convert('L')
            else: self.display_image = Image.fromarray(output_array)
            self.save_state()
            self.redraw_image_on_canvas()
            try:
                idx = self.enhancement_history_list.index("Smoothing (Custom)")
                self.enhancement_history_list[idx] = f"{filter_type} ({n}x{n})"
            except ValueError: self.enhancement_history_list.append(f"{filter_type} ({n}x{n})")
            display_text = ", ".join(self.enhancement_history_list[-4:])
            self.enhancement_combobox.set(display_text)
        except Exception as e: raise e
            
    def histogram_equalization(self):
        if not self.display_image: return
        try:
            img_gray = self.display_image.convert('L')
            equalized_image = ImageOps.equalize(img_gray)
            self.display_image = equalized_image.convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append("Histogram Equalization")
        except Exception as e: messagebox.showerror("Error", f"Error applying Histogram Equalization: {e}")
            
    def apply_gray_scale(self, event=None, from_filter=False):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        is_already_gray = False
        if self.display_image.mode in ['L', 'LA', '1']: is_already_gray = True
        elif self.display_image.mode == 'RGB':
            img_array = np.array(self.display_image)
            if (np.all(np.abs(img_array[:, :, 0] - img_array[:, :, 1]) < 3) and 
                np.all(np.abs(img_array[:, :, 0] - img_array[:, :, 2]) < 3)):
                is_already_gray = True
        
        if is_already_gray:
            messagebox.showinfo("Info", "The image is already grayscale. No conversion needed.")
            return

        temp_image = self.display_image.copy()
        temp_image = ImageOps.grayscale(temp_image)
        self.display_image = temp_image.convert('L')
        self.save_state()
        self.redraw_image_on_canvas()
        if from_filter: self.enhancement_history_list.append("Grayscale")
            
    def power_law_transform(self, gamma):
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.float64)
            normalized_array = img_array / 255.0
            new_array = np.power(normalized_array, gamma)
            new_array = np.clip((new_array * 255), 0, 255).astype(np.uint8)
            self.display_image = Image.fromarray(new_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append(f"Power-law (γ={gamma:.2f})")
        except Exception as e: messagebox.showerror("Error", f"Error applying Power Law: {e}")
            
    def log_transform(self):
        if not self.display_image: return
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.float64)
            c = 255 / np.log(1 + np.max(img_array))
            new_array = c * np.log(1 + img_array)
            new_array = np.clip(new_array, 0, 255).astype(np.uint8)
            self.display_image = Image.fromarray(new_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append("Log transformation")
        except Exception as e: messagebox.showerror("Error", f"Error applying Log Transformation: {e}")
            
    def inverse_log_transform(self):
        if not self.display_image: return
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.float64)
            img_array_norm = img_array / 255.0
            c_factor = 255.0 / (np.exp(1) - 1)
            new_array = c_factor * (np.exp(img_array_norm) - 1)
            new_array = np.clip(new_array, 0, 255).astype(np.uint8)
            self.display_image = Image.fromarray(new_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append("Inverse Log transformation")
        except Exception as e: messagebox.showerror("Error", f"Error applying Inverse Log Transformation: {e}")
            
    def bit_plane_slicing(self, bit_plane):
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.uint8)
            new_array = (img_array >> bit_plane) & 1
            new_array = new_array * 255
            self.display_image = Image.fromarray(new_array.astype(np.uint8)).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append(f"Bit plane slicing (Bit={bit_plane})")
        except Exception as e: messagebox.showerror("Error", f"Error applying Bit Plane Slicing: {e}")
            
    def contrast_stretching(self, r_min, r_max, s_min, s_max):
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.float64)
            new_array = np.zeros_like(img_array, dtype=np.float64)
            mask1 = img_array < r_min
            if r_min != 0: new_array[mask1] = (s_min / r_min) * img_array[mask1]
            else: new_array[mask1] = s_min
            mask2 = (img_array >= r_min) & (img_array <= r_max)
            if (r_max - r_min) != 0: new_array[mask2] = s_min + (s_max - s_min) / (r_max - r_min) * (img_array[mask2] - r_min)
            else: new_array[mask2] = s_max
            mask3 = img_array > r_max
            if (255 - r_max) != 0: new_array[mask3] = s_max + (255 - s_max) / (255 - r_max) * (img_array[mask3] - r_max)
            else: new_array[mask3] = s_max
            new_array = np.clip(new_array, 0, 255).astype(np.uint8)
            self.display_image = Image.fromarray(new_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append(f"Contrast stretching (r={r_min}:{r_max}, s={s_min}:{s_max})")
        except Exception as e: messagebox.showerror("Error", f"Error applying Contrast Stretching: {e}")
            
    def thresholding_slicing(self, points, filter_name, mode=None):
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.uint8)
            new_array = img_array.copy()
            
            # --- Global Thresholding Logic ---
            if filter_name == "Thresholding (Global)":
                T = points[0]
                new_array[img_array > T] = 255
                new_array[img_array <= T] = 0
                param_str = f"(T={T})"
                
            elif filter_name == "Gray-level slicing":
                A, B = points[0], points[1]
                region_of_interest = (img_array >= A) & (img_array <= B)
                new_array[region_of_interest] = 255
                outside_region = ~region_of_interest
                if mode == "Mode 1":
                    new_array[outside_region] = 0
                    mode_abbr = "Zero"
                else:
                    pass 
                    mode_abbr = "Keep"
                param_str = f"({A}-{B}, {mode_abbr})"
                
            self.display_image = Image.fromarray(new_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            # 💡 Note: filter_name.replace(' (Global)', '') to ensure history looks clean
            self.enhancement_history_list.append(f"{filter_name.replace(' (Global)', '')} {param_str}")
        except Exception as e: messagebox.showerror("Error", f"Error applying {filter_name}: {e}")

    # --- Consolidated Thresholding Dialog (Advanced UI) ---
    def show_thresholding_dialog(self):
        theme = self.current_theme
        dialog = tk.Toplevel(self.root, bg=theme["APP_BG"])
        dialog.title("Advanced Thresholding")
        dialog.geometry("400x320") # Adjusted height
        dialog.transient(self.root)
        dialog.grab_set()

        # 1. Type Selection
        tk.Label(dialog, text="Select Thresholding Type:", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI Semibold", 11)).pack(pady=(15, 5), padx=20, anchor='w')
        
        types = [
            "Global Thresholding", # 🆕 فصلناهم هنا
            "Binary Thresholding", # 🆕 فصلناهم هنا
            "Binary Inv", 
            "To Zero", 
            "To Zero Inv", 
            "Truncate", 
            "Auto - Otsu", 
            "Adaptive Thresholding (Mean)"
        ]
        type_var = tk.StringVar(value=types[0])
        type_combobox = ttk.Combobox(dialog, values=types, textvariable=type_var, state="readonly", font=("Segoe UI", 10))
        type_combobox.pack(fill="x", padx=20, pady=5)

        # 2. Container for Dynamic Inputs
        inputs_container = tk.Frame(dialog, bg=theme["APP_BG"])
        inputs_container.pack(fill="both", expand=True, padx=20, pady=10)

        # A. Threshold Frame (for Binary, Truncate, etc.)
        t_frame = tk.Frame(inputs_container, bg=theme["APP_BG"])
        tk.Label(t_frame, text="Threshold (0-255):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(anchor='w', pady=(5,0))
        t_entry = tk.Entry(t_frame, width=20, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        t_entry.insert(0, "127")
        t_entry.pack(anchor='w', pady=(0, 5), fill="x")

        # B. Adaptive Frame (for Block Size & C)
        adaptive_frame = tk.Frame(inputs_container, bg=theme["APP_BG"])
        
        # Block Size
        tk.Label(adaptive_frame, text="Block Size (Odd, e.g., 11):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(anchor='w', pady=(5,0))
        block_entry = tk.Entry(adaptive_frame, width=20, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        block_entry.insert(0, "11")
        block_entry.pack(anchor='w', pady=(0, 5), fill="x")
        
        # Constant C
        tk.Label(adaptive_frame, text="Constant C (e.g., 2):", bg=theme["APP_BG"], fg=theme["TEXT_COLOR"], font=("Segoe UI", 10)).pack(anchor='w', pady=(5,0))
        c_entry = tk.Entry(adaptive_frame, width=20, bg=theme["GLASS_FRAME_BG"], fg=theme["TEXT_COLOR"], insertbackground=theme["TEXT_COLOR"], bd=1, relief=tk.FLAT, highlightbackground=theme["GLASS_BORDER_COLOR"], highlightthickness=1, font=("Segoe UI", 10))
        c_entry.insert(0, "2")
        c_entry.pack(anchor='w', pady=(0, 5), fill="x")

        # C. Otsu Label (Just information)
        otsu_label = tk.Label(inputs_container, text="ℹ️ Threshold calculated automatically.", bg=theme["APP_BG"], fg=theme["ACCENT_BLUE"], font=("Segoe UI", 9, "italic"))

        # --- Logic to toggle visibility ---
        def update_inputs(event=None):
            selection = type_var.get()
            
            # Hide everything first
            t_frame.pack_forget()
            adaptive_frame.pack_forget()
            otsu_label.pack_forget()
            
            # Show relevant
            if "Adaptive" in selection:
                adaptive_frame.pack(fill="x", pady=5)
            elif "Otsu" in selection:
                otsu_label.pack(anchor="w", pady=10)
            else:
                t_frame.pack(fill="x", pady=5)

        # Bind the update function
        type_combobox.bind("<<ComboboxSelected>>", update_inputs)
        
        # Call once to set initial state
        update_inputs()

        # --- Apply Button Logic ---
        def on_apply():
            mode = type_var.get()
            params = {}
            try:
                if "Adaptive" in mode:
                    params['block'] = int(block_entry.get())
                    params['C'] = int(c_entry.get())
                    if params['block'] % 2 == 0:
                         messagebox.showerror("Error", "Block size must be an odd integer.")
                         return
                elif "Otsu" in mode:
                    pass # No params needed
                else:
                    # Standard types need Threshold
                    params['T'] = int(t_entry.get())
                    if not (0 <= params['T'] <= 255):
                         messagebox.showerror("Error", "Threshold must be between 0 and 255.")
                         return

                self.apply_advanced_thresholding(mode, params)
                dialog.destroy()
            except ValueError:
                messagebox.showerror("Error", "Please enter valid numeric values.")

        self.create_dialog_button(dialog, "Apply Thresholding", on_apply, accent_color_key="ACCENT_BLUE").pack(side="bottom", pady=20, padx=20, fill="x")

    def apply_advanced_thresholding(self, mode_name, params):
        try:
            img_array = np.array(self.display_image.convert('L'), dtype=np.float64)
            out_array = img_array.copy()
            hist_str = ""
            
            # Logic
            if "Adaptive" in mode_name:
                block_size = params['block']
                C = params['C']
                # Using PIL's box blur as an approximation of mean filter for adaptive threshold
                blur = self.display_image.convert('L').filter(ImageFilter.BoxBlur(block_size // 2))
                mean_array = np.array(blur, dtype=np.float64)
                out_array = np.where(img_array > (mean_array - C), 255, 0)
                hist_str = f"Adaptive Mean (B={block_size}, C={C})"

            elif "Otsu" in mode_name:
                pixel_counts = np.bincount(img_array.astype(int).ravel(), minlength=256)
                total_pixels = img_array.size
                current_max_variance = 0
                threshold = 0
                sum_total = np.dot(np.arange(256), pixel_counts)
                sum_bg, weight_bg = 0, 0
                for t in range(256):
                    weight_bg += pixel_counts[t]
                    if weight_bg == 0: continue
                    weight_fg = total_pixels - weight_bg
                    if weight_fg == 0: break
                    sum_bg += t * pixel_counts[t]
                    mean_bg = sum_bg / weight_bg
                    mean_fg = (sum_total - sum_bg) / weight_fg
                    variance = weight_bg * weight_fg * ((mean_bg - mean_fg) ** 2)
                    if variance > current_max_variance:
                        current_max_variance = variance
                        threshold = t
                T = threshold
                out_array = np.where(img_array > T, 255, 0)
                hist_str = f"Thresh Otsu (T={T})"
            
            else:
                T = params['T']
                if "Binary Inv" in mode_name:
                    out_array = np.where(img_array > T, 0, 255)
                    hist_str = f"Thresh Binary Inv (T={T})"
                elif "Global" in mode_name: # Handle Global specifically
                    out_array = np.where(img_array > T, 255, 0)
                    hist_str = f"Thresh Global (T={T})"
                elif "Binary" in mode_name: # Handle Binary specifically
                    out_array = np.where(img_array > T, 255, 0)
                    hist_str = f"Thresh Binary (T={T})"
                elif "To Zero Inv" in mode_name:
                    out_array = np.where(img_array > T, 0, img_array)
                    hist_str = f"Thresh To Zero Inv (T={T})"
                elif "To Zero" in mode_name:
                    out_array = np.where(img_array > T, img_array, 0)
                    hist_str = f"Thresh To Zero (T={T})"
                elif "Truncate" in mode_name:
                    out_array = np.where(img_array > T, T, img_array)
                    hist_str = f"Thresh Truncate (T={T})"

            self.display_image = Image.fromarray(out_array.astype(np.uint8)).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append(hist_str)
            display_text = ", ".join(self.enhancement_history_list[-4:])
            self.enhancement_combobox.set(display_text)

        except Exception as e:
            messagebox.showerror("Thresholding Error", f"Error in {mode_name}: {e}")
            
    def apply_enhancement_filter(self, event):
        filter_name = self.enhancement_combobox.get()
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            self.enhancement_combobox.set("Select operation")
            return
        if filter_name == "Select operation": return
        
        applied = False
        
        # --- Trigger Dialogs/Specific Logic ---
        if filter_name == "Thresholding (Advanced)":
             self.show_thresholding_dialog()
             return
             
        # تم حذف Thresholding (Global) من هنا
            
        elif filter_name == "Negative":
            temp_image = self.display_image.copy().convert('L') 
            temp_image = ImageOps.invert(temp_image)
            self.display_image = temp_image.convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.enhancement_history_list.append(filter_name)
            applied = True
        elif filter_name == "Grayscale":
            self.apply_gray_scale(from_filter=True) 
            applied = True
        elif filter_name == "Log transformation":
            self.log_transform() 
            applied = True
        elif filter_name == "Inverse Log transformation":
            self.inverse_log_transform() 
            applied = True
        elif filter_name == "Power-law":
            gamma = self.get_float_input("Power-Law (Gamma)", "If Gamma > 1 The image will darkness \nIf Gamma < 1 The image will brightness \n Enter Gamma value :", min_val=0.01)
            if gamma is not None:
                self.power_law_transform(gamma) 
                applied = True
        elif filter_name == "Bit plane slicing (0-7)":
            bit = self.get_int_input("Bit Plane Slicing", "Enter Bit plane (0-7):", min_val=0, max_val=7)
            if bit is not None and 0 <= bit <= 7:
                self.bit_plane_slicing(bit) 
                applied = True
        elif filter_name == "Contrast Adjustment":
            from PIL import ImageEnhance
            temp_image = self.display_image.copy().convert('L')
            enhancer = ImageEnhance.Contrast(temp_image)
            factor = self.get_float_input("Contrast Adjustment", "Enter Contrast Factor (e.g., 0.5 to 3.0):", min_val=0.01)
            if factor is not None:
                temp_image = enhancer.enhance(factor)
                self.display_image = temp_image.convert('L') 
                self.save_state()
                self.redraw_image_on_canvas()
                self.enhancement_history_list.append(f"{filter_name} (Factor={factor:.2f})")
                applied = True
        
        # تم حذف Sharpening (LoG) المستقل من هنا

        elif filter_name == "Sharpening (Edges Detection)":
            mode_result = self.get_sharpening_mode_input()
            mode = mode_result['mode']
            if mode is None: return
            
            temp_image = self.display_image.copy()
            
            try:
                if mode == "Sharpening":
                    from PIL import ImageEnhance
                    factor = self.get_float_input("Sharpening Strength", 
                                                  "Enter Sharpness Factor:\n1.0 = Original\n2.0 = Strong\n5.0+ = Extreme", 
                                                  min_val=0.0)
                    
                    if factor is not None:
                        enhancer = ImageEnhance.Sharpness(temp_image)
                        temp_image = enhancer.enhance(factor)
                        history_entry = f"Sharpening (Factor={factor})"
                        applied = True
                    else:
                        return

                elif mode == "Sobel":
                    temp_image = temp_image.convert('L').filter(ImageFilter.FIND_EDGES)
                    history_entry = "Edge Detection (Sobel)"
                    applied = True
                elif mode == "Laplacian":
                    gray_temp = temp_image.convert('L') 
                    laplacian_kernel = [0, 1, 0, 1, -4, 1, 0, 1, 0]
                    temp_image = gray_temp.filter(ImageFilter.Kernel((3, 3), laplacian_kernel, 1, 0))
                    history_entry = "Edge Detection (Laplacian)"
                    applied = True
                elif mode == "Canny":
                    # 1. Get Inputs
                    t1 = self.get_int_input("Canny", "Lower Threshold (e.g. 50):", 0, 255)
                    if t1 is None: return
                    t2 = self.get_int_input("Canny", "Upper Threshold (e.g. 150):", 0, 255)
                    if t2 is None: return

                    # 2. Convert PIL to OpenCV
                    # Canny requires a grayscale image in uint8
                    img_cv = np.array(temp_image.convert('L')) 

                    # 3. Apply Canny
                    edges = cv2.Canny(img_cv, t1, t2)

                    # 4. Convert back to PIL
                    temp_image = Image.fromarray(edges)
                    history_entry = f"Edge Detection (Canny T1={t1}, T2={t2})"
                    applied = True

                elif mode == "LoG": # 🆕 تم نقل كود LoG هنا
                    sigma = self.get_float_input("LoG", "Enter Sigma (e.g., 1.0):", min_val=0.1)
                    if sigma is not None:
                        # 1. Gaussian Blur (Smoothing)
                        temp_image = temp_image.convert('L')
                        temp_image = temp_image.filter(ImageFilter.GaussianBlur(radius=sigma))
                        # 2. Laplacian (Edge Detection)
                        laplacian_kernel = [0, 1, 0, 1, -4, 1, 0, 1, 0]
                        temp_image = temp_image.filter(ImageFilter.Kernel((3, 3), laplacian_kernel, 1, 0))
                        
                        history_entry = f"Edge Detection (LoG σ={sigma:.1f})"
                        applied = True
                    else:
                        return
                
                if applied:
                    if self.display_image.mode == 'L' and temp_image.mode != 'L':
                             self.display_image = temp_image.convert('L')
                    else:
                             self.display_image = temp_image
                             
                    self.save_state()
                    self.redraw_image_on_canvas()
                    self.enhancement_history_list.append(history_entry)

            except Exception as e:
                messagebox.showerror("Error", f"Error applying {mode} filter: {e}")
                applied = False
        elif filter_name == "Smoothing":
            mode_result = self.get_smoothing_mode_input()
            filter_type = mode_result['mode']
            n = mode_result['n']
            if filter_type and n:
                self.enhancement_history_list.append("Smoothing (Custom)")
                kernel = self.create_filter_kernel(filter_type, n)
                if kernel is not None:
                    try:
                        self.apply_convolution(kernel, n, filter_type, n)
                        applied = True
                    except Exception as e: messagebox.showerror("Convolution Error", f"Error applying {filter_type} filter: {e}")
                if not applied and self.enhancement_history_list and self.enhancement_history_list[-1].startswith("Smoothing"):
                    self.enhancement_history_list.pop()
                    display_text = ", ".join(self.enhancement_history_list[-4:])
                    self.enhancement_combobox.set(display_text if self.enhancement_history_list else "Select operation")
                return
            else: return 
        elif filter_name == "Gray-level slicing":
            result = self.get_slicing_mode_input()
            r_min, r_max, mode = result['r_min'], result['r_max'], result['mode']
            if r_min is not None and r_max is not None:
                self.thresholding_slicing([r_min, r_max], filter_name, mode)
                applied = True
        elif filter_name == "Contrast stretching":
            r_min = self.get_int_input("Contrast Stretching", "Enter r_min (0-255):", min_val=0, max_val=255)
            r_max = self.get_int_input("Contrast Stretching", "Enter r_max (0-255):", min_val=0, max_val=255)
            s_min = self.get_int_input("Contrast Stretching", "Enter s_min (0-255):", min_val=0, max_val=255)
            s_max = self.get_int_input("Contrast Stretching", "Enter s_max (0-255):", min_val=0, max_val=255)
            if all(v is not None for v in [r_min, r_max, s_min, s_max]) and r_min <= r_max and s_min <= s_max:
                self.contrast_stretching(r_min, r_max, s_min, s_max) 
                applied = True
            elif all(v is not None for v in [r_min, r_max, s_min, s_max]): messagebox.showwarning("Warning", "Ensure r_min <= r_max and s_min <= s_max.")
        elif filter_name == "Histogram Equalization":
            self.histogram_equalization()
            applied = True
        
        if applied:
            display_text = ", ".join(self.enhancement_history_list[-4:])
            self.enhancement_combobox.set(display_text)

    def apply_salt_and_pepper_noise(self, density, salt_vs_pepper_ratio):
        if not self.display_image: return
        try:
            img_array = np.array(self.display_image.convert('L'))
            number_of_pixels = int(np.ceil(density * img_array.size))
            num_salt = int(np.ceil(number_of_pixels * salt_vs_pepper_ratio))
            coords = [np.random.randint(0, i - 1, num_salt) for i in img_array.shape]
            img_array[tuple(coords)] = 255
            num_pepper = int(np.ceil(number_of_pixels * (1.0 - salt_vs_pepper_ratio)))
            coords = [np.random.randint(0, i - 1, num_pepper) for i in img_array.shape]
            img_array[tuple(coords)] = 0
            self.display_image = Image.fromarray(img_array).convert('L')
            self.save_state()
            self.redraw_image_on_canvas()
            self.restoration_history_list.append(f"Salt & Pepper (d={density}, r={salt_vs_pepper_ratio})") # 🆕 تغيير من noise
        except Exception as e:
            messagebox.showerror("Error", f"Error adding S&P noise: {e}")
            
    # 🆕 دالة جديدة لزر Salt & Pepper المنفرد
    def apply_salt_and_pepper_noise_standalone(self):
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        params = self.get_noise_params_input("Salt-and-Pepper Noise")
        density, ratio = params['p1'], params['p2']
        
        if density is not None and ratio is not None:
            self.apply_salt_and_pepper_noise(density, ratio)
            # بما أن الضوضاء أصبحت زراً منفرداً، سنستخدم قائمة restoration لتسجيلها
            self.update_comboboxes_ui() # تحديث القوائم الأخرى
            messagebox.showinfo("Success", f"Salt & Pepper Noise applied.")


    # 🆕 دالة جديدة للـ Restoration (تحتوي على Median/Max/Min و Gaussian Blur)
    def apply_restoration_filter(self, event):
        filter_name = self.restoration_combobox.get()
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            self.restoration_combobox.set("Select operation")
            return
        if filter_name == "Select operation": return
        
        applied = False
        try:
            temp_image = self.display_image.copy()
            history_entry = filter_name

            # التحقق من كافة العمليات المورفولوجية بما فيها الجديدة
            morph_ops = ["Morphological Erosion", "Morphological Dilation", "Morphological Opening", "Morphological Closing"]

            if filter_name in morph_ops: 
                
                if temp_image.mode != 'L':
                    messagebox.showwarning("Warning", "Morphological operations work best on grayscale/binary images. Converting to Grayscale.")
                    temp_image = temp_image.convert('L')
                    
                size = self.get_int_input("Kernel Size", "Enter the square kernel size (odd integer, e.g., 3, 5):", min_val=3, max_val=15, is_kernel_size=True)
                if size is None: return

                kernel = np.ones((size, size), np.uint8)
                img_cv = np.array(temp_image, dtype=np.uint8)
                
                if filter_name == "Morphological Erosion":
                    processed_img_cv = cv2.erode(img_cv, kernel, iterations=1)
                elif filter_name == "Morphological Dilation":
                    processed_img_cv = cv2.dilate(img_cv, kernel, iterations=1)
                elif filter_name == "Morphological Opening": # 🆕 المنطق الجديد للـ Opening
                    processed_img_cv = cv2.morphologyEx(img_cv, cv2.MORPH_OPEN, kernel)
                elif filter_name == "Morphological Closing": # 🆕 المنطق الجديد للـ Closing
                    processed_img_cv = cv2.morphologyEx(img_cv, cv2.MORPH_CLOSE, kernel)

                temp_image = Image.fromarray(processed_img_cv)
                history_entry = f"{filter_name} ({size}x{size})"
                applied = True

            elif filter_name == "Gaussian Blur (Noise Reduction)":
                radius = self.get_float_input("Gaussian Blur", "Enter the radius/sigma value (e.g., 2.0):", min_val=0.1, max_val=10.0)
                if radius is not None:
                    temp_image = temp_image.filter(ImageFilter.GaussianBlur(radius=radius))
                    history_entry = f"Gaussian Blur (σ={radius:.1f})"
                    applied = True

            elif filter_name == "Median Filter":
                size = self.get_int_input("Median Filter", "Enter the kernel size (odd integer, e.g., 3, 5):", min_val=3, max_val=15, is_kernel_size=True)
                if size is not None: 
                    temp_image = temp_image.filter(ImageFilter.MedianFilter(size=size))
                    history_entry = f"Median Filter ({size}x{size})"
                    applied = True

            elif filter_name == "Max Filter": 
                size = self.get_int_input("Max Filter", "Enter the kernel size (odd integer, e.g., 3, 5):", min_val=3, max_val=15, is_kernel_size=True)
                if size is not None:
                    temp_image = temp_image.filter(ImageFilter.MaxFilter(size=size))
                    history_entry = f"Max Filter ({size}x{size})"
                    applied = True

            elif filter_name == "Min Filter": 
                size = self.get_int_input("Min Filter", "Enter the kernel size (odd integer, e.g., 3, 5):", min_val=3, max_val=15, is_kernel_size=True)
                if size is not None:
                    temp_image = temp_image.filter(ImageFilter.MinFilter(size=size))
                    history_entry = f"Min Filter ({size}x{size})"
                    applied = True

            if applied:
                self.display_image = temp_image
                self.save_state()
                self.redraw_image_on_canvas()
                self.restoration_history_list.append(history_entry)
                display_text = ", ".join(self.restoration_history_list[-4:])
                self.restoration_combobox.set(display_text)
            else: 
                self.restoration_combobox.set("Select operation")
                
        except Exception as e:
            messagebox.showerror("Restoration Error", f"An error occurred: {e}")
            self.restoration_combobox.set("Select operation")


    # --- 🆕 Frequency Domain Logic ---
    def apply_frequency_domain_filter(self, event):
        filter_name = self.frequency_combobox.get()
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            self.frequency_combobox.set("Select operation")
            return
        if filter_name == "Select operation": return
        
        # 1. Inputs
        if "Gaussian" in filter_name:
             prompt_text = "Enter Cutoff Frequency (D0 / Sigma):"
        else:
             prompt_text = "Enter Cutoff Frequency (D0):"
        
        d0 = self.get_int_input(filter_name, prompt_text, min_val=1, max_val=5000)
        if d0 is None: return

        try:
            # 2. Pre-processing: Convert to Grayscale & Float
            img_gray = self.display_image.convert('L')
            img_array = np.array(img_gray)
            
            # 3. DFT
            dft = cv2.dft(np.float32(img_array), flags=cv2.DFT_COMPLEX_OUTPUT)
            dft_shift = np.fft.fftshift(dft)
            
            rows, cols = img_array.shape
            crow, ccol = rows//2, cols//2
            
            # 4. Filter Mask Creation
            mask = np.zeros((rows, cols, 2), np.float32)
            
            # Create a coordinate grid
            y, x = np.ogrid[:rows, :cols]
            # Calculate distance from center (D(u,v))
            dist_from_center = np.sqrt((x - ccol)**2 + (y - crow)**2)
            
            if "Ideal" in filter_name:
                if "Low Pass" in filter_name:
                    # Ideal Low Pass: 1 inside D0, 0 outside
                    mask_area = dist_from_center <= d0
                    mask[mask_area] = 1
                elif "High Pass" in filter_name:
                    # Ideal High Pass: 0 inside D0, 1 outside
                    mask_area = dist_from_center > d0
                    mask[mask_area] = 1
                    
            elif "Gaussian" in filter_name:
                # Gaussian Formula: H(u,v) = e^(-D^2 / 2*D0^2)
                response = np.exp(-(dist_from_center**2) / (2 * (d0**2)))
                if "Low Pass" in filter_name:
                    mask[:,:,0] = response
                    mask[:,:,1] = response
                elif "High Pass" in filter_name:
                    mask[:,:,0] = 1 - response
                    mask[:,:,1] = 1 - response
            
            # 5. Apply Filter
            fshift = dft_shift * mask
            
            # 6. IDFT
            f_ishift = np.fft.ifftshift(fshift)
            img_back = cv2.idft(f_ishift)
            img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
            
            # 7. Post-processing (Normalize to 0-255)
            cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)
            img_back = np.uint8(img_back)
            
            # 8. Update UI
            self.display_image = Image.fromarray(img_back)
            self.save_state()
            self.redraw_image_on_canvas()
            
            hist_entry = f"{filter_name} (D0={d0})"
            self.frequency_history_list.append(hist_entry)
            display_text = ", ".join(self.frequency_history_list[-4:])
            self.frequency_combobox.set(display_text)
            
        except Exception as e:
            messagebox.showerror("Frequency Domain Error", f"An error occurred: {e}")

    def apply_geometric_operation(self, event):
        operation_name = self.geometric_combobox.get()
        if not self.display_image:
            messagebox.showwarning("Warning", "Please upload an image first.")
            self.geometric_combobox.set("Select operation")
            return
        if operation_name == "Select operation": return
        applied = False 
        operation_history_entry = operation_name 
        temp_image = self.display_image.copy()
        w, h = temp_image.size
        try:
            if operation_name == "Translation":
                dx = self.get_int_input("Translation", "Enter horizontal shift :", min_val=-w, max_val=w)
                dy = self.get_int_input("Translation", "Enter vertical shift :", min_val=-h, max_val=h)
                if dx is not None and dy is not None:
                    temp_image = temp_image.transform(temp_image.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy))
                    operation_history_entry = f"{operation_name} (dx={dx}, dy={dy})"
                    applied = True
            elif operation_name == "Rotation":
                angle = self.get_rotation_angle()
                if angle is not None:
                    temp_image = temp_image.rotate(angle, expand=True)
                    operation_history_entry = f"{operation_name} ({angle}°)"
                    applied = True
            elif operation_name == "Scaling":
                sx = self.get_float_input("Scaling ", "Enter horizontal scale :", min_val=0.01)
                sy = self.get_float_input("Scaling ", "Enter vertical scale :", min_val=0.01)
                if sx is not None and sy is not None:
                    new_w = int(w * sx)
                    new_h = int(h * sy)
                    if new_w <= 0 or new_h <= 0:
                        messagebox.showwarning("Scaling Error", "Scaling resulted in zero or negative dimensions.")
                        return 
                    temp_image = temp_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    operation_history_entry = f"{operation_name} (sx={sx:.2f}, sy={sy:.2f})"
                    applied = True
            elif operation_name == "Skewing":
                shear_x = self.get_float_input("Skewing ", "Enter horizontal shear factor :", min_val=-10.0, max_val=10.0)
                shear_y = self.get_float_input("Skewing ", "Enter vertical shear factor :", min_val=-10.0, max_val=10.0)
                if shear_x is not None and shear_y is not None:
                    temp_image = temp_image.transform(temp_image.size, Image.Transform.AFFINE, (1, shear_x, 0, shear_y, 1, 0))
                    operation_history_entry = f"{operation_name} (Sx={shear_x:.2f}, Sy={shear_y:.2f})"
                    applied = True
            elif operation_name == "Reflection X-axis":
                temp_image = temp_image.transform(temp_image.size, Image.Transform.AFFINE, (1, 0, 0, 0, -1, h))
                operation_history_entry = operation_name
                applied = True
            elif operation_name == "Reflection Y-axis":
                temp_image = temp_image.transform(temp_image.size, Image.Transform.AFFINE, (-1, 0, w, 0, 1, 0))
                operation_history_entry = operation_name
                applied = True
            elif operation_name == "Reflection X & Y-axes":
                temp_image = temp_image.transform(temp_image.size, Image.Transform.AFFINE, (-1, 0, w, 0, -1, h))
                operation_history_entry = operation_name
                applied = True
            if applied:
                self.display_image = temp_image
                self.save_state()
                self.redraw_image_on_canvas()
                if not self.geometric_history_list or not operation_history_entry.startswith(self.geometric_history_list[-1].split('(')[0]):
                    self.geometric_history_list.append(operation_history_entry)
            display_text = ", ".join(self.geometric_history_list[-4:])
            self.geometric_combobox.set(display_text)
        except Exception as e:
            messagebox.showerror("Geometric Error", f"Error applying {operation_name}: {e}")
            display_text = ", ".join(self.geometric_history_list[-4:])
            self.geometric_combobox.set(display_text)
            
    def draw_histogram(self):
        self.histogram_canvas.delete("all")
        c_width = self.histogram_canvas.winfo_width()
        if c_width < 10: c_width = 270
        c_height = self.histogram_canvas.winfo_height()
        if c_height < 10: c_height = 180

        if not self.display_image:
            center_x = c_width / 2
            center_y = c_height / 2
            text_color = self.current_theme["TEXT_COLOR"]
            self.histogram_canvas.create_text(center_x, center_y, text="Load image to view Histogram", fill=text_color, anchor="center")
            self.dynamic_range_label.config(text="Dynamic Range: N/A")
            self.average_label.config(text="Average Intensity: N/A") 
            return
        
        img_gray = self.display_image.convert('L')
        img_array = np.array(img_gray)
        hist, bins = np.histogram(img_array, bins=256, range=(0, 256))
        
        avg_intensity = np.mean(img_array)
        self.average_label.config(text=f"Average Intensity: {avg_intensity:.2f}")
        
        non_zero_indices = np.where(hist > 0)[0]
        if non_zero_indices.size > 0:
            min_intensity, max_intensity = non_zero_indices[0], non_zero_indices[-1]
            dynamic_range = max_intensity - min_intensity + 1
            range_text = f"Dynamic Range: [{min_intensity}:{max_intensity}] (Width: {dynamic_range})"
        else: range_text = "Dynamic Range: 0"
        
        if self.is_dark_mode: self.dynamic_range_label.config(text=range_text, bg=self.current_theme["WIDGET_BG"], fg=self.current_theme["WIDGET_FG"])
        else: self.dynamic_range_label.config(text=range_text, bg=self.current_theme["GLASS_FRAME_BG"], fg=self.current_theme["TEXT_COLOR"])
        
        max_val = np.max(hist)
        margin_bottom = 20
        margin_top = 10
        margin_left = 10
        margin_right = 10
        graph_width = c_width - (margin_left + margin_right)
        graph_height = c_height - (margin_bottom + margin_top)
        
        grid_color = self.current_theme["GRID_COLOR"]
        text_color = self.current_theme["TEXT_COLOR"]
        fill_color = self.current_theme["HIST_FILL"]
        outline_color = self.current_theme["HIST_OUTLINE"]

        grid_steps = 4
        for i in range(grid_steps + 1):
            y_level = margin_top + (i * (graph_height / grid_steps))
            self.histogram_canvas.create_line(margin_left, y_level, c_width - margin_right, y_level, fill=grid_color, dash=(2, 2))
        
        points = []
        points.append(margin_left)
        points.append(c_height - margin_bottom)
        for i in range(256):
            if max_val > 0: h = (hist[i] / max_val) * graph_height
            else: h = 0
            x = margin_left + (i / 255) * graph_width
            y = c_height - margin_bottom - h
            points.append(x)
            points.append(y)
        points.append(margin_left + graph_width)
        points.append(c_height - margin_bottom)

        self.histogram_canvas.create_polygon(points, fill=fill_color, outline="")
        line_points = points[2:-2] 
        if len(line_points) >= 4:
                self.histogram_canvas.create_line(line_points, fill=outline_color, width=1)

        base_y = c_height - margin_bottom
        self.histogram_canvas.create_line(margin_left, base_y, c_width - margin_right, base_y, fill=text_color)
        self.histogram_canvas.create_text(margin_left, c_height - 5, text="0", fill=text_color, font=("Segoe UI", 8), anchor="w")
        self.histogram_canvas.create_text(c_width/2, c_height - 5, text="128", fill=text_color, font=("Segoe UI", 8), anchor="center")
        self.histogram_canvas.create_text(c_width - margin_right, c_height - 5, text="255", fill=text_color, font=("Segoe UI", 8), anchor="e")
            
    def draw_original_image(self):
        self.original_canvas.delete("all")
        if not self.original_image: return
        self.original_canvas.update_idletasks()
        canvas_w = self.original_canvas.winfo_width()
        canvas_h = self.original_canvas.winfo_height()
        if canvas_w < 10: canvas_w = 250
        if canvas_h < 10: canvas_h = 250
        
        img_width, img_height = self.original_image.size
        ratio = min(canvas_w / img_width, canvas_h / img_height)
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)
        if new_width <= 0 or new_height <= 0: return
        resized_image = self.original_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self.original_canvas_image = ImageTk.PhotoImage(resized_image)
        center_x = canvas_w / 2
        center_y = canvas_h / 2
        self.original_canvas.create_image(center_x, center_y, image=self.original_canvas_image, anchor="center")
        
    def update_image_info_label(self):
        if self.display_image:
            # 1. Dimensions (M, N)
            w, h = self.display_image.size
            rows = h  # M
            cols = w  # N
            
            # 2. Depth (k) - bits per pixel
            bands = self.display_image.getbands()
            mode = self.display_image.mode
            
            # Calculate raw memory size (uncompressed)
            if mode == '1':
                raw_size_bytes = (w * h) / 8
                depth = 1 # Bit depth for formula
            elif mode in ['L', 'P']:
                raw_size_bytes = w * h
                depth = 8
            elif mode in ['RGB', 'YCbCr', 'LAB', 'HSV']:
                raw_size_bytes = w * h * 3
                depth = 24
            elif mode in ['RGBA', 'CMYK']:
                raw_size_bytes = w * h * 4
                depth = 32
            else:
                raw_size_bytes = w * h * len(bands)
                depth = len(bands) * 8

            # 3. Resolution & Size Formulas (Academic)
            resolution_val = rows * cols
            size_bits = rows * cols * depth
            size_str = f"{size_bits} bits"
            
            # --- 4. Quality Metrics (RMSE, SNR, PSNR) ---
            rmse_str = "N/A"
            snr_str = "N/A"
            psnr_str = "N/A"

            # Check if original exists and dimensions match
            if self.original_image and self.display_image.size == self.original_image.size:
                try:
                    img_org = np.array(self.original_image.convert('L'), dtype=np.float64)
                    img_mod = np.array(self.display_image.convert('L'), dtype=np.float64)

                    diff = img_org - img_mod
                    mse = np.mean(diff ** 2)

                    if mse == 0:
                        rmse_str = "0.00"
                        snr_str = "Inf" 
                        psnr_str = "Inf" 
                    else:
                        rmse = math.sqrt(mse)
                        rmse_str = f"{rmse:.2f}"
                        psnr = 20 * math.log10(255.0 / rmse)
                        psnr_str = f"{psnr:.2f} dB"
                        signal_power = np.sum(img_org ** 2)
                        noise_power = np.sum(diff ** 2)
                        snr = 10 * math.log10(signal_power / noise_power)
                        snr_str = f"{snr:.2f} dB"
                except Exception:
                    rmse_str = "Err"

            elif self.original_image and self.display_image.size != self.original_image.size:
                rmse_str = "Dim Mismatch"
                snr_str = "Dim Mismatch"
                psnr_str = "Dim Mismatch"

            # --- 5. Disk Size Calculation (High Precision) ---
            disk_size_str = "N/A"
            size_bytes_disk = 0
            
            if self.file_path and os.path.exists(self.file_path):
                size_bytes_disk = os.path.getsize(self.file_path)
                size_kb_disk = size_bytes_disk / 1024
                # هنا زودنا الدقة لـ 4 أرقام عشرية
                disk_size_str = f"{size_kb_disk/1024:.4f} MB" if size_kb_disk > 1024 else f"{size_kb_disk:.4f} KB"
                
            # Constructing the text
            info_text = (f"Rows: {rows} | Cols: {cols} | Depth: {depth} ({mode})\n"
                         f"Resolution (M*N): {resolution_val} | Size: {size_str}\n"
                         f"RMSE: {rmse_str} | SNR: {snr_str} | PSNR: {psnr_str}")
            
            size_mb_ram = raw_size_bytes / 1024 / 1024
            # 1. زودنا دقة الرامات لـ 4 أرقام (.4f)
            # 2. شيلنا الـ CR خالص من الـ String ده
            mem_text = f"Memory (RAM): {size_mb_ram:.4f} MB | Disk Size: {disk_size_str}" 
            self.memory_size_label.config(text=mem_text)
            # --------------------------------------------------

        else:
            info_text = "Image Info: N/A"
            self.memory_size_label.config(text="Memory Size: N/A")

        # Apply config based on theme
        if self.is_dark_mode:
            self.info_label.config(text=info_text, bg=self.current_theme["WIDGET_BG"], fg=self.current_theme["WIDGET_FG"])
            self.memory_size_label.config(bg=self.current_theme["WIDGET_BG"], fg=self.current_theme["WIDGET_FG"]) 
        else:
            self.info_label.config(text=info_text, bg=self.current_theme["GLASS_FRAME_BG"], fg=self.current_theme["TEXT_COLOR"])
            self.memory_size_label.config(bg=self.current_theme["GLASS_FRAME_BG"], fg=self.current_theme["TEXT_COLOR"]) 

    def on_canvas_resize(self, event):
        if self.original_image: self.redraw_image_on_canvas()
            
    def redraw_image_on_canvas(self):
        self.root.update_idletasks()
        self.update_image_info_label()
        if not self.display_image:
            self.draw_histogram()
            return
            
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width < 50 or canvas_height < 50: return

        top_bar_height = 60                
        padding_around = 20                
        available_height = canvas_height - top_bar_height
        safe_width = canvas_width - (padding_around * 2)
        safe_height = available_height - (padding_around * 2)
        if safe_width <= 0 or safe_height <= 0: return

        img_width, img_height = self.display_image.size
        ratio_w = safe_width / img_width
        ratio_h = safe_height / img_height
        ratio = min(ratio_w, ratio_h)
        self.img_scale_ratio = ratio 
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)
        self.displayed_img_w = new_width
        self.displayed_img_h = new_height

        if new_width <= 0 or new_height <= 0:
              self.canvas.delete("all")
              return
              
        resized_image = self.display_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self.canvas_image = ImageTk.PhotoImage(resized_image)
        self.canvas.delete("all")
        
        center_x = canvas_width / 2
        base_center_y = top_bar_height + (available_height / 2)
        center_y = base_center_y - 20 

        self.displayed_img_x = center_x - (new_width / 2)
        self.displayed_img_y = center_y - (new_height / 2)

        self.canvas.create_image(center_x, center_y, image=self.canvas_image, anchor="center", tags="image_item")
        
        if self.is_cropping and self.crop_rect_id: self.canvas.delete(self.crop_rect_id)
        self.draw_histogram()
        
    def show_help_dialog(self):
        help_window = tk.Toplevel(self.root, bg=self.current_theme["APP_BG"])
        help_window.title("Help & Formulas")
        help_window.geometry("800x600")
        help_window.focus_set() 
        text_frame = tk.Frame(help_window, bg=self.current_theme["APP_BG"])
        text_frame.pack(padx=10, pady=10, fill="both", expand=True)
        scrollbar = tk.Scrollbar(text_frame)
        text_widget = tk.Text(text_frame, wrap="word", yscrollcommand=scrollbar.set, font=("Segoe UI", 11), bg=self.current_theme["HEADER_BG"], fg=self.current_theme["TEXT_COLOR"], relief=tk.FLAT, bd=1, highlightbackground=self.current_theme["GLASS_BORDER_COLOR"], highlightthickness=1)
        scrollbar.config(command=text_widget.yview)
        scrollbar.pack(side="right", fill="y")
        text_widget.pack(side="left", fill="both", expand=True)
        text_widget.tag_configure("header", font=("Segoe UI", 16, "bold"), justify="center", foreground=self.current_theme["ACCENT_BLUE"], background=self.current_theme["HEADER_BG"])
        text_widget.tag_configure("subheader", font=("Segoe UI Semibold", 13), foreground=self.current_theme["ACCENT_RED"])
        text_widget.tag_configure("section_header", font=("Segoe UI", 12, "bold"), foreground=self.current_theme["TEXT_COLOR"])
        text_widget.tag_configure("formula", font=("Courier", 12), foreground=self.current_theme["ACCENT_GREEN"])
        text_widget.tag_configure("separator", foreground=self.current_theme["GLASS_BORDER_COLOR"])
        
        def generate_content():
            content = []
            def append_text(text, tag=""):
                content.append((text, tag))
                return tag
                
            append_text("💡 Image Processing Toolbox Help & Manual\n", "header")
            
            append_text("\n" + "="*70 + "\n", "separator")
            append_text("\n## ⚙️ Main Controls & Image Info:\n", "section_header")
            
            append_text("\n- Top Bar Buttons:", "subheader")
            append_text("💾 Save Image: Saves the currently displayed, processed image.\n", "formula")
            append_text("🗜️ Compress Image: Opens a dialog for lossy (JPEG Quality), lossless (PNG Level), or Huffman compression.\n", "formula")
            append_text("🔄 Reset to Original: Discards all processing history and reverts the displayed image to the original uploaded file.\n", "formula")
            append_text("✂️ Crop Selection: Toggles crop mode. Click and drag on the image, then click the button again to crop and apply.\n", "formula")
            append_text("⚫ Convert to Grayscale: Applies standard grayscale conversion (RGB to L).\n", "formula")
            append_text("🧂 Apply Salt & Pepper Noise: Adds Salt & Pepper noise immediately after specifying density/ratio parameters.\n", "formula")
            append_text("📝 Extract Text (OCR): Uses Pytesseract to perform Optical Character Recognition on the current image.\n", "formula")
            append_text("⛶ Toggle Full View: Hides the Original Image preview for more focus on the main canvas.\n", "formula")
            
            append_text("\n- Status/History (Undo/Redo):", "subheader")
            append_text("Undo/Redo: Allows stepping backward/forward through major image modifications. ", "formula")
            append_text("Image Info: Shows M (Rows), N (Cols), Depth, Mode, and Quality Metrics (RMSE, SNR, PSNR) against the Original Image (if dimensions match).\n", "formula")
            append_text("Compression Ratio (CR): The ratio of the image's uncompressed RAM size to its original disk file size (CR = RAM Size / Disk Size).\n", "formula")
            
            append_text("\n" + "="*70 + "\n", "separator")
            append_text("\n## ✨ Enhancement & Point Operations:\n", "section_header")
            
            append_text("\n- Negative:", "subheader")
            append_text("Description: Inverts the pixel intensity levels. Used to enhance details in the dark areas of the original image.\n")
            append_text(r"Formula: $s = L - 1 - r$ (where $L=256$ for 8-bit images)\n", "formula")
            
            append_text("\n- Log transformation (Logarithmic):", "subheader")
            append_text("Description: Compresses high-intensity values and expands low-intensity values. Useful for enhancing dark details.\n")
            append_text(r"Formula: $s = c \cdot \log(1 + r)$\n", "formula")
            
            append_text("\n- Power-law (Gamma Correction):", "subheader")
            append_text(r"Description: Controls image contrast and brightness. $\gamma < 1$ brightens, $\gamma > 1$ darkens.\n", "formula")
            
            append_text("\n- Thresholding (Global):", "subheader")
            append_text("Description: Converts the image to binary (black/white) based on a single threshold ($T$).\n")
            append_text(r"Rule: $s = 255$ if $r > T$, else $0$\n", "formula")

            append_text("\n- Sharpening (LoG):", "subheader")
            append_text(r"Description: Laplacian of Gaussian (LoG) is a multi-step edge detector: Gaussian smoothing followed by Laplacian operator. It detects edges (zero-crossings) while reducing noise.", "formula")
            
            append_text("\n" + "="*70 + "\n", "separator")
            append_text("\n## 🖼️ Restoration & Denoising:\n", "section_header")
            
            append_text("\n- Median Filter:", "subheader")
            append_text("Description: Non-linear filter, replaces pixel value with the median of its neighborhood. Highly effective for **Salt-and-Pepper** noise.", "formula")
            
            append_text("\n- Morphological Erosion/Dilation:", "subheader")
            append_text("Description: Fundamental operations (Erosion shrinks, Dilation expands) using a kernel, typically used for noise removal on binary images or separating/joining elements. ", "formula")
            
            # --- 🆕 إضافة شرح الـ Opening & Closing في الـ Help ---
            append_text("\n- Morphological Opening/Closing:", "subheader")
            append_text("Description: Opening (Erosion then Dilation) is best for removing small bright noise objects. Closing (Dilation then Erosion) is best for filling small dark holes/cracks.", "formula")

            append_text("\n- Salt-and-Pepper Noise (Injection):", "subheader")
            append_text("Description: Adds random pixels set to minimum (0, pepper) or maximum (255, salt) intensity.\n")
            append_text(r"Rule: A random fraction of pixels are set to $0$ or $255$.\n", "formula")
            
            append_text("\n" + "="*70 + "\n", "separator")
            append_text("\n## 📐 Geometric Operations:\n", "section_header")
            append_text(r"Description: These transformations map input coordinates $(x, y)$ to output coordinates $(x', y')$ using matrix multiplication.", "formula")
            append_text("\n- Translation:", "subheader")
            append_text(r"Description: Shifts the image by $(\Delta x, \Delta y)$.", "formula")
            append_text(r"Matrix: $\begin{pmatrix} 1 & 0 & \Delta x \\ 0 & 1 & \Delta y \\ 0 & 0 & 1 \end{pmatrix}$\n", "formula")
            
            append_text("\n- Rotation:", "subheader")
            append_text(r"Description: Rotates the image by angle $\theta$ around the origin (or center).", "formula")
            append_text(r"Matrix: $\begin{pmatrix} \cos \theta & -\sin \theta & 0 \\ \sin \theta & \cos \theta & 0 \\ 0 & 0 & 1 \end{pmatrix}$\n", "formula")
            
            append_text("\n" + "="*70 + "\n", "separator")
            
            text_widget.config(state=tk.NORMAL)
            text_widget.delete('1.0', tk.END)
            for text, tag in content:

                text_widget.insert(tk.END, text, tag)
            text_widget.config(state=tk.DISABLED)
            
        generate_content()
        help_window.focus_set()

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessorToolbox(root)
    root.mainloop()

