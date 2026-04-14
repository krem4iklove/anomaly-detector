import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import subprocess
import tensorflow as tf
import os
import sys
import datetime
import time

sys.path.insert(0, os.path.expanduser('~/Desktop/anomaly_detector'))

try:
    from database import init_db, save_anomaly, get_last_anomalies, get_stats
    from anomaly_types import detect_anomaly_type, explain_anomaly, get_type_explanation
    DB_AVAILABLE = True
except:
    DB_AVAILABLE = False

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MODELS_PATH  = os.path.expanduser('~/Desktop/anomaly_detector/models/')
LOGS_PATH    = os.path.expanduser('~/Desktop/anomaly_detector/logs/')
FEATURES     = ['n_flows','n_packets','n_bytes','tcp_udp_ratio_packets',
                'tcp_udp_ratio_bytes','dir_ratio_packets','dir_ratio_bytes',
                'avg_duration','avg_ttl','sum_n_dest_asn','sum_n_dest_ports','sum_n_dest_ip']
THRESHOLD    = 0.1563
NORMAL_STATS = {'n_flows_mean':35000,'n_bytes_mean':2e9,
                'dir_ratio_mean':0.5,'ports_mean':400,'duration_mean':12}

# ── Подробные объяснения типов аномалий ──────────────────────────
ANOMALY_FULL_EXPLAIN = {
    'DDoS атака': {
        'icon': '💥',
        'color': '#ff3b3b',
        'title': 'DDoS АТАКА (Distributed Denial of Service)',
        'what': 'Кто-то отправляет миллионы запросов на сервер одновременно, чтобы перегрузить его и сделать недоступным для обычных пользователей.',
        'signs': [
            'n_flows резко вырос — слишком много соединений за короткое время',
            'Большинство трафика входящий — сервер атакован снаружи',
            'Соединения очень короткие — боты не ждут ответа',
            'Много разных IP-адресов источников — атака распределённая',
        ],
        'danger': 'ВЫСОКАЯ — сервер может стать недоступным',
        'action': 'Включить rate-limiting, заблокировать подозрительные IP-диапазоны',
    },
    'Утечка данных': {
        'icon': '🔓',
        'color': '#ff8c00',
        'title': 'УТЕЧКА ДАННЫХ (Data Exfiltration)',
        'what': 'Кто-то или что-то отправляет большие объёмы данных наружу из сети. Возможно вредоносное ПО сливает файлы или базы данных.',
        'signs': [
            'dir_ratio близко к 1.0 — почти весь трафик исходящий (аномально)',
            'n_bytes очень высокий — передаётся много данных',
            'Трафик идёт на внешние IP-адреса',
            'Соединения длинные — идёт непрерывная передача',
        ],
        'danger': 'КРИТИЧЕСКАЯ — конфиденциальные данные покидают сеть',
        'action': 'Немедленно проверить какой процесс отправляет данные, изолировать узел',
    },
    'Сканирование портов': {
        'icon': '🔍',
        'color': '#ffcc00',
        'title': 'СКАНИРОВАНИЕ ПОРТОВ (Port Scanning)',
        'what': 'Кто-то проверяет какие порты открыты на серверах. Это обычно первый шаг перед атакой — злоумышленник ищет уязвимости.',
        'signs': [
            'sum_n_dest_ports очень высокий — перебираются тысячи портов',
            'Соединения очень короткие — просто проверка "открыт/закрыт"',
            'n_flows высокий при малом n_bytes — пустые запросы',
            'Один IP обращается ко многим портам подряд',
        ],
        'danger': 'СРЕДНЯЯ — разведка перед атакой',
        'action': 'Заблокировать IP сканировщика, проверить открытые порты',
    },
    'Туннелирование': {
        'icon': '🕳️',
        'color': '#9b59b6',
        'title': 'ТУННЕЛИРОВАНИЕ (Traffic Tunneling)',
        'what': 'Кто-то скрывает трафик внутри разрешённых протоколов. Например, управление вредоносным ПО прячется внутри DNS или HTTPS запросов.',
        'signs': [
            'avg_duration очень высокий — соединения не закрываются часами',
            'Трафик идёт на нестандартные порты',
            'Необычное соотношение размера пакетов',
            'Регулярные "heartbeat" соединения через одинаковые интервалы',
        ],
        'danger': 'ВЫСОКАЯ — возможно управление вредоносным ПО',
        'action': 'Анализировать DNS запросы, проверить долгоживущие соединения',
    },
    'UDP флуд': {
        'icon': '🌊',
        'color': '#e74c3c',
        'title': 'UDP ФЛУД (UDP Flood)',
        'what': 'Атакующий отправляет огромное количество UDP пакетов чтобы перегрузить сеть. UDP не требует установки соединения — идеально для флуда.',
        'signs': [
            'tcp_udp_ratio близко к 0 — почти нет TCP, только UDP',
            'n_packets очень высокий — миллионы пакетов',
            'n_bytes высокий — большой объём мусорного трафика',
            'Трафик приходит с разных адресов одновременно',
        ],
        'danger': 'ВЫСОКАЯ — перегрузка канала связи',
        'action': 'Фильтрация UDP на уровне firewall, rate-limiting',
    },
    'Аномальный объём данных': {
        'icon': '📦',
        'color': '#3498db',
        'title': 'АНОМАЛЬНЫЙ ОБЪЁМ ДАННЫХ',
        'what': 'Объём передаваемых данных в 10 и более раз превышает норму. Может означать как атаку так и неисправность системы.',
        'signs': [
            'n_bytes в 10+ раз выше нормального уровня',
            'Резкий скачок в определённый момент времени',
            'Может быть связан с резервным копированием или обновлением',
        ],
        'danger': 'СРЕДНЯЯ — требует расследования',
        'action': 'Определить источник трафика, проверить плановые задачи',
    },
    'Неизвестная аномалия': {
        'icon': '❓',
        'color': '#95a5a6',
        'title': 'НЕИЗВЕСТНАЯ АНОМАЛИЯ',
        'what': 'Модели обнаружили отклонение от нормального поведения, но оно не совпадает с известными паттернами атак.',
        'signs': [
            'Комбинация нескольких признаков отклоняется от нормы',
            'Не соответствует ни одному известному типу атаки',
            'Может быть новым типом угрозы или нестандартной активностью',
        ],
        'danger': 'НЕОПРЕДЕЛЁННАЯ — требует ручного анализа',
        'action': 'Сохранить трафик для детального анализа специалистом',
    },
    'Норма': {
        'icon': '✅',
        'color': '#00ff88',
        'title': 'ТРАФИК В НОРМЕ',
        'what': 'Обе модели (Isolation Forest и Autoencoder) не обнаружили признаков аномальной активности. Трафик соответствует нормальным паттернам.',
        'signs': [
            'n_flows в пределах нормы',
            'Соотношение TCP/UDP стандартное',
            'Направление трафика сбалансировано',
            'Продолжительность соединений нормальная',
        ],
        'danger': 'НЕТ',
        'action': 'Продолжать мониторинг',
    },
}


def load_models():
    try:
        m  = joblib.load(MODELS_PATH+'isolation_forest.pkl')
        sc = joblib.load(MODELS_PATH+'scaler.pkl')
        ae = tf.keras.models.load_model(MODELS_PATH+'autoencoder.keras')
        return m, sc, ae
    except:
        return None, None, None


def pcap_to_df(pcap_path):
    result = subprocess.run(
        ['tshark','-r',pcap_path,'-T','fields',
         '-e','frame.time_epoch','-e','ip.src','-e','ip.dst',
         '-e','tcp.srcport','-e','tcp.dstport',
         '-e','udp.srcport','-e','udp.dstport',
         '-e','frame.len','-e','ip.proto','-e','ip.ttl',
         '-E','header=y','-E','separator=,'],
        capture_output=True, text=True)
    lines = result.stdout.strip().split('\n')
    data  = [l.split(',') for l in lines[1:] if len(l.split(','))>=8]
    if not data:
        return None, None
    df_raw = pd.DataFrame(data, columns=[
        'time','src_ip','dst_ip','tcp_sport','tcp_dport',
        'udp_sport','udp_dport','frame_len','proto','ttl'])
    for c in ['frame_len','proto','ttl','time']:
        df_raw[c] = pd.to_numeric(df_raw[c], errors='coerce').fillna(0)
    df_raw['dport']  = df_raw['tcp_dport'].where(df_raw['tcp_dport']!='', df_raw['udp_dport'])
    df_raw['is_tcp'] = (df_raw['proto']==6).astype(float)
    df = pd.DataFrame({
        'n_flows':               [len(df_raw)],
        'n_packets':             [len(df_raw)],
        'n_bytes':               [df_raw['frame_len'].sum()],
        'tcp_udp_ratio_packets': [df_raw['is_tcp'].mean()],
        'tcp_udp_ratio_bytes':   [df_raw[df_raw['is_tcp']==1]['frame_len'].sum()/max(df_raw['frame_len'].sum(),1)],
        'dir_ratio_packets':     [0.5],
        'dir_ratio_bytes':       [0.5],
        'avg_duration':          [df_raw['time'].max()-df_raw['time'].min()],
        'avg_ttl':               [df_raw['ttl'].mean()],
        'sum_n_dest_asn':        [df_raw['dst_ip'].nunique()],
        'sum_n_dest_ports':      [df_raw['dport'].nunique()],
        'sum_n_dest_ip':         [df_raw['dst_ip'].nunique()]})
    return df, df_raw


def save_session(session_dir, fname, total, both, pct, anom_type,
                 explanations, df, rec_err, pred_if, pred_ae):
    os.makedirs(session_dir, exist_ok=True)
    now     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    only_if = int(((pred_if==-1)&(pred_ae==0)).sum())
    only_ae = int(((pred_if==1) &(pred_ae==1)).sum())

    info    = ANOMALY_FULL_EXPLAIN.get(anom_type, ANOMALY_FULL_EXPLAIN['Неизвестная аномалия'])
    lines = [
        "="*60,
        "   ANOMALY DETECTOR — ОТЧЁТ ОБ АНАЛИЗЕ",
        "="*60,
        f"Дата и время : {now}",
        f"Файл         : {fname}",
        "-"*60,
        f"Записей      : {total:,}",
        f"Аномалий     : {both:,}",
        f"Процент      : {pct:.2f}%",
        f"Только IF    : {only_if:,}",
        f"Только AE    : {only_ae:,}",
        "-"*60,
        f"Тип          : {info['title']}",
        f"Угроза       : {info['danger']}",
        "",
        "ЧТО ПРОИЗОШЛО:",
        f"  {info['what']}",
        "",
        "ПРИЗНАКИ АНОМАЛИИ:",
    ]
    for s in info['signs']:
        lines.append(f"  • {s}")
    if explanations:
        lines += ["","КОНКРЕТНЫЕ ЗНАЧЕНИЯ:"]
        for e in explanations:
            lines.append(f"  {e}")
    lines += ["","РЕКОМЕНДУЕМЫЕ ДЕЙСТВИЯ:",f"  {info['action']}","="*60]
    with open(os.path.join(session_dir,"report.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(lines))

    df.to_csv(os.path.join(session_dir,"data.csv"), index=False)

    fig, axes = plt.subplots(1,2, figsize=(10,3.5), facecolor="#111c38")
    for ax in axes:
        ax.set_facecolor("#0a0f1e")
        ax.tick_params(colors='#7eb8d4', labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#1a3a6b')
    vals   = [total-both-only_if-only_ae, both, only_if, only_ae]
    colors = ['#00ff88','#ff3b3b','#ffcc00','#00d4ff']
    bars   = axes[0].bar(['Норма','IF+AE','Только IF','Только AE'], vals, color=colors, width=0.5)
    axes[0].set_title(f'Результат: {fname}', color='#7eb8d4', fontsize=9)
    axes[0].set_ylabel('Записей', color='#7eb8d4', fontsize=8)
    for bar,val in zip(bars,vals):
        if val>0:
            axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                         str(val), ha='center', va='bottom', color='white', fontsize=7)
    axes[1].hist(rec_err, bins=40, color='#1a3a6b', edgecolor='#00d4ff', linewidth=0.5)
    axes[1].axvline(x=THRESHOLD, color='#ff3b3b', linestyle='--', linewidth=1.5, label=f'Порог {THRESHOLD}')
    axes[1].set_title('Reconstruction Error', color='#7eb8d4', fontsize=9)
    axes[1].set_xlabel('Ошибка', color='#7eb8d4', fontsize=8)
    axes[1].legend(fontsize=7, labelcolor='#7eb8d4', facecolor='#0a0f1e')
    status_txt = "🚨 АНОМАЛИЯ" if both>0 else "✅ НОРМА"
    fig.suptitle(f"{status_txt}  |  {now}", color='#ff3b3b' if both>0 else '#00ff88', fontsize=10)
    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(session_dir,"result.png"), dpi=120,
                bbox_inches='tight', facecolor="#111c38")
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
class AnomalyApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🛡️  Anomaly Detector")
        self.geometry("1400x860")
        self.minsize(1200,720)
        self.configure(fg_color="#0a0f1e")

        self.model_if = self.scaler = self.autoencoder = None
        self.log_entries  = []
        self.is_recording = False
        self.record_proc  = None
        self.record_start = None
        self.record_timer = None
        self.capture_path = "/tmp/live_capture.pcap"

        self._build_ui()
        self._load_models_async()
        if DB_AVAILABLE:
            init_db()

    # ── UI ───────────────────────────────────────────────────
    def _build_ui(self):
        hdr = ctk.CTkFrame(self, fg_color="#0d1528", corner_radius=0, height=64)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="🛡️  ANOMALY DETECTOR",
                     font=ctk.CTkFont(family="Courier", size=22, weight="bold"),
                     text_color="#00d4ff").pack(side="left", padx=24, pady=14)
        self.status_label = ctk.CTkLabel(hdr, text="⚙️  Загрузка...",
                                          font=ctk.CTkFont(size=13), text_color="#7eb8d4")
        self.status_label.pack(side="right", padx=24)

        self.tabs = ctk.CTkTabview(self, fg_color="#0d1528",
                                   segmented_button_fg_color="#060c1a",
                                   segmented_button_selected_color="#1a3a6b",
                                   segmented_button_selected_hover_color="#00d4ff",
                                   text_color="#7eb8d4",
                                   segmented_button_unselected_color="#060c1a")
        self.tabs.pack(fill="both", expand=True, padx=16, pady=12)
        self.tabs.add("🔍  Анализ")
        self.tabs.add("📋  История")
        self.tabs.add("📁  Сессии")
        self._build_analysis_tab()
        self._build_history_tab()
        self._build_sessions_tab()

    def _build_analysis_tab(self):
        tab = self.tabs.tab("🔍  Анализ")
        tab.configure(fg_color="transparent")
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)

        # ── Левая ──
        left = ctk.CTkFrame(tab, fg_color="#0d1528", corner_radius=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0,8))
        left.rowconfigure(4, weight=1)
        left.columnconfigure(0, weight=1)

        # === БЛОК ЗАПИСИ ТРАФИКА ===
        rec_frame = ctk.CTkFrame(left, fg_color="#0d1f0d", corner_radius=12,
                                  border_color="#00ff88", border_width=1)
        rec_frame.grid(row=0, column=0, sticky="ew", padx=16, pady=(16,6))

        ctk.CTkLabel(rec_frame, text="🎙️  ЗАХВАТ ЖИВОГО ТРАФИКА",
                     font=ctk.CTkFont(family="Courier", size=11, weight="bold"),
                     text_color="#00ff88").pack(anchor="w", padx=14, pady=(10,4))

        rec_row = ctk.CTkFrame(rec_frame, fg_color="transparent")
        rec_row.pack(fill="x", padx=14, pady=(0,8))

        self.rec_btn = ctk.CTkButton(
            rec_row, text="🔴  Начать запись",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#1a3a1a", hover_color="#00ff88",
            text_color="#00ff88", corner_radius=8, height=38, width=160,
            command=self._toggle_recording)
        self.rec_btn.pack(side="left", padx=(0,8))

        self.rec_analyze_btn = ctk.CTkButton(
            rec_row, text="▶  Анализировать запись",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#1a3a6b", hover_color="#00d4ff",
            text_color="white", corner_radius=8, height=38,
            command=self._analyze_capture, state="disabled")
        self.rec_analyze_btn.pack(side="left", expand=True, fill="x")

        self.rec_status = ctk.CTkLabel(
            rec_frame, text="Готов к записи  |  Интерфейс: eth0",
            font=ctk.CTkFont(family="Courier", size=11), text_color="#4a8a4a")
        self.rec_status.pack(anchor="w", padx=14, pady=(0,10))

        # Прогресс записи
        self.rec_progress = ctk.CTkProgressBar(rec_frame, fg_color="#0a1a0a",
                                                progress_color="#00ff88", height=3)
        self.rec_progress.pack(fill="x", padx=14, pady=(0,10))
        self.rec_progress.set(0)

        # === БЛОК ЗАГРУЗКИ ФАЙЛА ===
        uf = ctk.CTkFrame(left, fg_color="#111c38", corner_radius=12)
        uf.grid(row=1, column=0, sticky="ew", padx=16, pady=(0,6))
        ctk.CTkLabel(uf, text="📂  ЗАГРУЗКА ФАЙЛА (CSV / PCAP)",
                     font=ctk.CTkFont(family="Courier", size=11, weight="bold"),
                     text_color="#7eb8d4").pack(anchor="w", padx=14, pady=(10,4))

        br = ctk.CTkFrame(uf, fg_color="transparent")
        br.pack(fill="x", padx=14, pady=(0,8))
        self.upload_btn = ctk.CTkButton(
            br, text="📂  Выбрать файл",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#1a3a6b", hover_color="#00d4ff",
            text_color="white", corner_radius=8, height=38,
            command=self._choose_file)
        self.upload_btn.pack(side="left", expand=True, fill="x", padx=(0,8))
        self.analyze_btn = ctk.CTkButton(
            br, text="▶  Анализ",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#ff3b3b", hover_color="#ff6b6b",
            text_color="white", corner_radius=8, height=38, width=110,
            command=self._analyze, state="disabled")
        self.analyze_btn.pack(side="right")

        self.file_label = ctk.CTkLabel(uf, text="Файл не выбран",
                                        font=ctk.CTkFont(size=12), text_color="#4a6080")
        self.file_label.pack(anchor="w", padx=14, pady=(0,8))

        # Прогресс анализа
        self.progress = ctk.CTkProgressBar(left, fg_color="#111c38",
                                           progress_color="#00d4ff", height=4)
        self.progress.grid(row=2, column=0, sticky="ew", padx=16, pady=(0,6))
        self.progress.set(0)

        # Карточки метрик
        mf = ctk.CTkFrame(left, fg_color="transparent")
        mf.grid(row=3, column=0, sticky="ew", padx=16, pady=(0,6))
        for i in range(4):
            mf.columnconfigure(i, weight=1)
        self.metric_cards = {}
        for i,(key,label,icon,color) in enumerate([
            ("total","Записей","📊","#1a3a6b"),
            ("anomalies","Аномалий","🔴","#3b1a1a"),
            ("percent","Процент","📈","#1a2b1a"),
            ("type","Угроза","⚠️","#2b2a1a")]):
            card = ctk.CTkFrame(mf, fg_color=color, corner_radius=10)
            card.grid(row=0, column=i, padx=3, sticky="ew")
            ctk.CTkLabel(card, text=icon, font=ctk.CTkFont(size=18)).pack(pady=(8,2))
            vl = ctk.CTkLabel(card, text="—",
                               font=ctk.CTkFont(family="Courier", size=16, weight="bold"),
                               text_color="#00d4ff")
            vl.pack()
            ctk.CTkLabel(card, text=label, font=ctk.CTkFont(size=10),
                         text_color="#7eb8d4").pack(pady=(0,6))
            self.metric_cards[key] = vl

        # График
        cf = ctk.CTkFrame(left, fg_color="#111c38", corner_radius=12)
        cf.grid(row=4, column=0, sticky="nsew", padx=16, pady=(0,16))
        ctk.CTkLabel(cf, text="ВИЗУАЛИЗАЦИЯ",
                     font=ctk.CTkFont(family="Courier", size=11, weight="bold"),
                     text_color="#7eb8d4").pack(anchor="w", padx=14, pady=(8,2))
        self.fig, self.axes = plt.subplots(1,2, figsize=(8,2.8), facecolor="#111c38")
        for ax in self.axes:
            ax.set_facecolor("#0a0f1e")
            ax.tick_params(colors='#7eb8d4', labelsize=7)
            for sp in ax.spines.values():
                sp.set_color('#1a3a6b')
        self.canvas = FigureCanvasTkAgg(self.fig, master=cf)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(0,8))
        plt.tight_layout()
        self.canvas.draw()

        # ── Правая ──
        right = ctk.CTkFrame(tab, fg_color="#0d1528", corner_radius=14)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=3)
        right.rowconfigure(3, weight=2)
        right.columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="ОБЪЯСНЕНИЕ РЕЗУЛЬТАТА",
                     font=ctk.CTkFont(family="Courier", size=11, weight="bold"),
                     text_color="#7eb8d4").grid(row=0, column=0, sticky="w", padx=16, pady=(14,4))

        self.result_box = ctk.CTkTextbox(
            right, fg_color="#060c1a", text_color="#c8e6ff",
            font=ctk.CTkFont(family="Courier", size=12),
            corner_radius=10, border_color="#1a3a6b", border_width=1)
        self.result_box.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0,8))
        self.result_box.insert("end",
            "Загрузите файл или запишите трафик\nи нажмите ▶ Анализ\n\n"
            "Система объяснит:\n"
            "  • Что произошло в сети\n"
            "  • Почему это аномалия\n"
            "  • Какую опасность несёт\n"
            "  • Что делать")
        self.result_box.configure(state="disabled")

        lh = ctk.CTkFrame(right, fg_color="transparent")
        lh.grid(row=2, column=0, sticky="ew", padx=16, pady=(0,4))
        ctk.CTkLabel(lh, text="📋  ЛОГИ АКТИВНОСТИ",
                     font=ctk.CTkFont(family="Courier", size=11, weight="bold"),
                     text_color="#7eb8d4").pack(side="left")
        ctk.CTkButton(lh, text="Очистить", font=ctk.CTkFont(size=11),
                      width=70, height=24, fg_color="#1a2b3b", hover_color="#1a3a6b",
                      command=self._clear_logs).pack(side="right")

        self.log_box = ctk.CTkTextbox(
            right, fg_color="#060c1a", text_color="#a0c8a0",
            font=ctk.CTkFont(family="Courier", size=11),
            corner_radius=10, border_color="#1a3a6b", border_width=1)
        self.log_box.grid(row=3, column=0, sticky="nsew", padx=16, pady=(0,16))

        self._log("🟢 Приложение запущено")
        self._log("⚙️  Загрузка ML моделей...")

    # ── ЗАХВАТ ТРАФИКА ───────────────────────────────────────
    def _toggle_recording(self):
        if not self.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        try:
            self.record_proc = subprocess.Popen(
                ['sudo','tcpdump','-i','eth0','-w', self.capture_path, '-q'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.is_recording = True
            self.record_start = time.time()
            self.rec_btn.configure(text="⏹  Остановить запись",
                                   fg_color="#3a0000", hover_color="#ff3b3b",
                                   text_color="#ff3b3b")
            self.rec_analyze_btn.configure(state="disabled")
            self.rec_progress.set(0)
            self._log("🔴 Запись трафика началась (eth0)")
            self._update_rec_timer()
        except Exception as e:
            self._log(f"❌ Ошибка записи: {e}")
            messagebox.showerror("Ошибка",
                f"Не удалось начать запись.\nУбедитесь что tcpdump установлен.\n{e}")

    def _stop_recording(self):
        if self.record_proc:
            self.record_proc.terminate()
            self.record_proc = None
        self.is_recording = False
        if self.record_timer:
            self.after_cancel(self.record_timer)
        elapsed = int(time.time() - self.record_start) if self.record_start else 0
        self.rec_btn.configure(text="🔴  Начать запись",
                               fg_color="#1a3a1a", hover_color="#00ff88",
                               text_color="#00ff88")
        self.rec_analyze_btn.configure(state="normal")
        self.rec_status.configure(text=f"✅ Запись завершена  |  Длительность: {elapsed} сек",
                                   text_color="#00ff88")
        self.rec_progress.set(1.0)
        self._log(f"⏹ Запись остановлена ({elapsed} сек)")
        self.selected_path = self.capture_path
        self.file_label.configure(text=f"📄  live_capture.pcap  ({elapsed} сек записи)",
                                   text_color="#00ff88")
        self.analyze_btn.configure(state="normal")

    def _update_rec_timer(self):
        if not self.is_recording:
            return
        elapsed = int(time.time() - self.record_start)
        mins    = elapsed // 60
        secs    = elapsed % 60
        size    = os.path.getsize(self.capture_path) if os.path.exists(self.capture_path) else 0
        size_str = f"{size/1024:.0f} КБ" if size < 1024*1024 else f"{size/1024/1024:.1f} МБ"
        self.rec_status.configure(
            text=f"🔴 ЗАПИСЬ  {mins:02d}:{secs:02d}  |  Размер: {size_str}",
            text_color="#ff3b3b")
        # пульсирующий прогресс
        pulse = (elapsed % 10) / 10
        self.rec_progress.set(pulse)
        self.record_timer = self.after(500, self._update_rec_timer)

    def _analyze_capture(self):
        self.selected_path = self.capture_path
        self._analyze()

    # ── ЗАГРУЗКА ФАЙЛА ───────────────────────────────────────
    def _choose_file(self):
        path = filedialog.askopenfilename(
            title="Выберите файл",
            filetypes=[("Все форматы","*.csv *.pcap"),("CSV","*.csv"),("PCAP","*.pcap")])
        if not path:
            return
        self.selected_path = path
        fname    = os.path.basename(path)
        fsize    = os.path.getsize(path)
        size_str = f"{fsize/1024:.1f} КБ" if fsize<1024*1024 else f"{fsize/1024/1024:.1f} МБ"
        self.file_label.configure(text=f"📄  {fname}  ({size_str})", text_color="#00d4ff")
        self.analyze_btn.configure(state="normal")
        self._log(f"📂 Файл выбран: {fname} ({size_str})")

    # ── АНАЛИЗ ───────────────────────────────────────────────
    def _analyze(self):
        if not hasattr(self,'selected_path'):
            return
        if not self.model_if:
            messagebox.showerror("Ошибка","Модели не загружены!")
            return
        self.analyze_btn.configure(state="disabled")
        self.upload_btn.configure(state="disabled")
        self.progress.set(0)
        self._log("─"*42)
        self._log("🔍 Начало анализа...")
        threading.Thread(target=self._run_analysis, daemon=True).start()

    def _run_analysis(self):
        try:
            path  = self.selected_path
            ext   = os.path.splitext(path)[1].lower()
            fname = os.path.basename(path)
            self._set_progress(0.1)

            if ext=='.pcap':
                self._log("🔄 PCAP → CSV конвертация через tshark...")
                df, df_raw = pcap_to_df(path)
                if df is None:
                    self._log("❌ Ошибка: не удалось прочитать PCAP")
                    self._reset_buttons(); return
                self._log(f"✅ Конвертирован: {len(df_raw):,} пакетов")
            elif ext=='.csv':
                df = pd.read_csv(path)
                self._log(f"✅ CSV загружен: {len(df):,} строк")
            else:
                self._log("❌ Формат не поддерживается")
                self._reset_buttons(); return

            self._set_progress(0.3)
            missing = [f for f in FEATURES if f not in df.columns]
            if missing:
                self._log(f"❌ Нет колонок: {missing}")
                self._reset_buttons(); return

            X        = df[FEATURES].fillna(0)
            X_scaled = self.scaler.transform(X)
            self._set_progress(0.5)

            pred_if = self.model_if.predict(X_scaled)
            self._log("✅ Isolation Forest: анализ завершён")
            self._set_progress(0.65)

            X_pred  = self.autoencoder.predict(X_scaled, verbose=0)
            rec_err = np.mean(np.power(X_scaled-X_pred,2), axis=1)
            pred_ae = (rec_err>THRESHOLD).astype(int)
            self._log("✅ Autoencoder: анализ завершён")
            self._set_progress(0.8)

            mask    = (pred_if==-1)&(pred_ae==1)
            both    = int(mask.sum())
            only_if = int(((pred_if==-1)&(pred_ae==0)).sum())
            only_ae = int(((pred_if==1) &(pred_ae==1)).sum())
            total   = len(df)
            pct     = both/total*100 if total>0 else 0

            anom_type    = "Норма"
            explanations = []

            if both>0 and DB_AVAILABLE:
                anom_rows = df[mask]
                scores    = rec_err[mask]
                worst_row = anom_rows.iloc[scores.argmax()]
                anom_type, _ = detect_anomaly_type(worst_row.to_dict(), NORMAL_STATS)
                explanations  = explain_anomaly(worst_row.to_dict(), NORMAL_STATS)
                for i,(idx,row) in enumerate(anom_rows.iterrows()):
                    at,_ = detect_anomaly_type(row.to_dict(), NORMAL_STATS)
                    save_anomaly('app', at, row.to_dict(), float(scores[i]))

            # Сохраняем сессию
            now_str     = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            status_str  = anom_type if both>0 else "НОРМА"
            session_dir = os.path.join(LOGS_PATH, f"{now_str}_{fname}_{status_str}")
            save_session(session_dir, fname, total, both, pct, anom_type,
                         explanations, df, rec_err, pred_if, pred_ae)
            self._log(f"💾 Сессия: {os.path.basename(session_dir)}")

            self._set_progress(0.95)
            self._update_ui(total, both, only_if, only_ae, pct,
                            anom_type, explanations, rec_err, pred_if, pred_ae)
            self._set_progress(1.0)

            status = "🚨 АНОМАЛИЯ" if both>0 else "✅ НОРМА"
            self._log(f"{status} | Записей: {total:,} | Аномалий: {both:,} ({pct:.1f}%)")
            if both>0:
                self._log(f"⚠️  Тип угрозы: {anom_type}")
            self._log("─"*42)
            self._refresh_sessions()

        except Exception as e:
            self._log(f"❌ Ошибка: {str(e)}")
        finally:
            self._reset_buttons()

    # ── ОБНОВЛЕНИЕ UI ────────────────────────────────────────
    def _update_ui(self, total, both, only_if, only_ae, pct,
                   anom_type, explanations, rec_err, pred_if, pred_ae):
        info = ANOMALY_FULL_EXPLAIN.get(anom_type,
               ANOMALY_FULL_EXPLAIN['Неизвестная аномалия'])

        self.metric_cards["total"].configure(text=f"{total:,}")
        self.metric_cards["anomalies"].configure(
            text=f"{both:,}", text_color="#ff3b3b" if both>0 else "#00ff88")
        self.metric_cards["percent"].configure(
            text=f"{pct:.1f}%", text_color="#ff3b3b" if pct>5 else "#00ff88")
        short = anom_type[:13]+"…" if len(anom_type)>13 else anom_type
        self.metric_cards["type"].configure(
            text=short, text_color=info['color'])

        # ── Подробное объяснение ──
        self.result_box.configure(state="normal")
        self.result_box.delete("1.0","end")

        lines = []
        if both>0:
            lines += [
                f"{info['icon']}  {info['title']}",
                "═"*40,
                f"📊 Проверено  : {total:,} записей",
                f"🔴 Аномалий   : {both:,}  ({pct:.1f}%)",
                f"🟡 Только IF  : {only_if:,}",
                f"🔵 Только AE  : {only_ae:,}",
                f"⚡ Угроза     : {info['danger']}",
                "─"*40,
                "",
                "📖 ЧТО ПРОИЗОШЛО:",
                f"  {info['what']}",
                "",
                "🔎 ПОЧЕМУ МЫ ТАК РЕШИЛИ:",
            ]
            for s in info['signs']:
                lines.append(f"  • {s}")
            if explanations:
                lines += ["","📏 КОНКРЕТНЫЕ ЗНАЧЕНИЯ:"]
                for e in explanations:
                    lines.append(f"  {e}")
            lines += [
                "",
                "✔️  ЧТО ДЕЛАТЬ:",
                f"  {info['action']}",
            ]
        else:
            lines += [
                "✅  ТРАФИК В НОРМЕ",
                "═"*40,
                f"📊 Проверено  : {total:,} записей",
                f"🟡 Подозр. IF : {only_if:,}",
                f"🔵 Подозр. AE : {only_ae:,}",
                "─"*40,
                "",
                "📖 ЧТО ЭТО ЗНАЧИТ:",
                f"  {info['what']}",
                "",
                "🔎 ПРИЗНАКИ НОРМЫ:",
            ]
            for s in info['signs']:
                lines.append(f"  • {s}")
            lines += ["","✔️  Продолжайте мониторинг"]

        self.result_box.insert("end", "\n".join(lines))
        self.result_box.configure(state="disabled")

        # Графики
        for ax in self.axes:
            ax.clear(); ax.set_facecolor("#0a0f1e")
            ax.tick_params(colors='#7eb8d4', labelsize=7)
            for sp in ax.spines.values(): sp.set_color('#1a3a6b')

        vals   = [total-both-only_if-only_ae, both, only_if, only_ae]
        colors = ['#00ff88','#ff3b3b','#ffcc00','#00d4ff']
        bars   = self.axes[0].bar(['Норма','IF+AE','Только IF','Только AE'],
                                   vals, color=colors, width=0.5)
        self.axes[0].set_title('Результат', color='#7eb8d4', fontsize=9)
        self.axes[0].set_ylabel('Записей', color='#7eb8d4', fontsize=8)
        for bar,val in zip(bars,vals):
            if val>0:
                self.axes[0].text(bar.get_x()+bar.get_width()/2,
                                  bar.get_height()+0.3, str(val),
                                  ha='center', va='bottom', color='white', fontsize=7)

        self.axes[1].hist(rec_err, bins=40, color='#1a3a6b',
                          edgecolor='#00d4ff', linewidth=0.5)
        self.axes[1].axvline(x=THRESHOLD, color='#ff3b3b', linestyle='--',
                             linewidth=1.5, label=f'Порог {THRESHOLD}')
        self.axes[1].set_title('Reconstruction Error', color='#7eb8d4', fontsize=9)
        self.axes[1].set_xlabel('Ошибка', color='#7eb8d4', fontsize=8)
        self.axes[1].legend(fontsize=7, labelcolor='#7eb8d4', facecolor='#0a0f1e')
        self.fig.tight_layout(pad=1.2)
        self.canvas.draw()

    # ── ИСТОРИЯ ──────────────────────────────────────────────
    def _build_history_tab(self):
        tab = self.tabs.tab("📋  История")
        tab.configure(fg_color="transparent")
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(tab, fg_color="#111c38", corner_radius=12)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0,8))
        ctk.CTkLabel(hdr, text="ИСТОРИЯ АНАЛИЗОВ",
                     font=ctk.CTkFont(family="Courier", size=12, weight="bold"),
                     text_color="#7eb8d4").pack(side="left", padx=16, pady=12)
        ctk.CTkButton(hdr, text="🔄 Обновить", font=ctk.CTkFont(size=12),
                      fg_color="#1a3a6b", hover_color="#00d4ff", width=110, height=32,
                      command=self._refresh_history).pack(side="right", padx=16)

        self.history_box = ctk.CTkTextbox(tab, fg_color="#060c1a", text_color="#c8e6ff",
                                           font=ctk.CTkFont(family="Courier", size=12),
                                           corner_radius=10, border_color="#1a3a6b", border_width=1)
        self.history_box.grid(row=1, column=0, sticky="nsew")
        self._refresh_history()

    def _refresh_history(self):
        self.history_box.configure(state="normal")
        self.history_box.delete("1.0","end")
        if not DB_AVAILABLE:
            self.history_box.insert("end","База данных недоступна")
            self.history_box.configure(state="disabled")
            return
        rows = get_last_anomalies(50)
        if not rows:
            self.history_box.insert("end","История пуста. Запустите анализ файла.")
        else:
            self.history_box.insert("end",
                f"{'Время':<22}{'Тип аномалии':<28}{'n_flows':>12}{'n_bytes':>18}\n")
            self.history_box.insert("end","─"*82+"\n")
            for row in rows:
                ts,inst,atype,n_flows,n_bytes,score = row
                icon = ANOMALY_FULL_EXPLAIN.get(atype,{}).get('icon','❓')
                self.history_box.insert("end",
                    f"{ts:<22}{icon} {atype:<26}{int(n_flows):>12,}{int(n_bytes):>18,}\n")
        self.history_box.configure(state="disabled")

    # ── СЕССИИ ───────────────────────────────────────────────
    def _build_sessions_tab(self):
        tab = self.tabs.tab("📁  Сессии")
        tab.configure(fg_color="transparent")
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(tab, fg_color="#111c38", corner_radius=12)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0,8))
        ctk.CTkLabel(hdr, text="📁  ПАПКИ СЕССИЙ",
                     font=ctk.CTkFont(family="Courier", size=12, weight="bold"),
                     text_color="#7eb8d4").pack(side="left", padx=16, pady=12)
        br = ctk.CTkFrame(hdr, fg_color="transparent")
        br.pack(side="right", padx=16)
        ctk.CTkButton(br, text="🔄 Обновить", font=ctk.CTkFont(size=12),
                      fg_color="#1a3a6b", hover_color="#00d4ff", width=110, height=32,
                      command=self._refresh_sessions).pack(side="left", padx=(0,8))
        ctk.CTkButton(br, text="📂 Открыть папку", font=ctk.CTkFont(size=12),
                      fg_color="#1a2b3b", hover_color="#1a3a6b", width=130, height=32,
                      command=lambda: os.system(f"xdg-open {LOGS_PATH}")).pack(side="left")

        self.sessions_box = ctk.CTkTextbox(tab, fg_color="#060c1a", text_color="#c8e6ff",
                                            font=ctk.CTkFont(family="Courier", size=12),
                                            corner_radius=10, border_color="#1a3a6b", border_width=1)
        self.sessions_box.grid(row=1, column=0, sticky="nsew")
        self._refresh_sessions()

    def _refresh_sessions(self):
        self.sessions_box.configure(state="normal")
        self.sessions_box.delete("1.0","end")
        sessions = []
        if os.path.exists(LOGS_PATH):
            for name in sorted(os.listdir(LOGS_PATH), reverse=True):
                full = os.path.join(LOGS_PATH, name)
                if os.path.isdir(full):
                    sessions.append((name, full))
        if not sessions:
            self.sessions_box.insert("end","Сессий пока нет.\nЗапустите анализ — папка создастся автоматически.")
        else:
            self.sessions_box.insert("end", f"Найдено сессий: {len(sessions)}\n")
            self.sessions_box.insert("end","─"*80+"\n\n")
            for name, full in sessions:
                files    = [f for f in os.listdir(full) if os.path.isfile(os.path.join(full,f))]
                size     = sum(os.path.getsize(os.path.join(full,f)) for f in files)
                size_str = f"{size/1024:.1f} КБ"
                # Определяем иконку по имени сессии
                if "НОРМА" in name:
                    fold_icon = "✅"
                elif any(t in name for t in ["DDoS","Утечка","Сканир","Тунн","UDP","Аномал"]):
                    fold_icon = "🚨"
                else:
                    fold_icon = "📁"
                self.sessions_box.insert("end", f"{fold_icon}  {name}\n")
                self.sessions_box.insert("end", f"    Файлов: {len(files)}  |  Размер: {size_str}\n")
                for f in sorted(files):
                    icon = "📊" if f.endswith('.png') else "📄" if f.endswith('.txt') else "📋"
                    self.sessions_box.insert("end", f"    {icon}  {f}\n")
                self.sessions_box.insert("end","\n")
        self.sessions_box.configure(state="disabled")

    # ── Вспомогательные ──────────────────────────────────────
    def _load_models_async(self):
        def load():
            self.model_if, self.scaler, self.autoencoder = load_models()
            if self.model_if:
                self.status_label.configure(text="✅  Модели загружены", text_color="#00ff88")
                self._log("✅ Isolation Forest загружен")
                self._log("✅ Autoencoder загружен")
                self._log("✅ Система готова к анализу")
            else:
                self.status_label.configure(text="❌  Ошибка загрузки", text_color="#ff3b3b")
                self._log("❌ Ошибка загрузки моделей — проверьте папку models/")
        threading.Thread(target=load, daemon=True).start()

    def _log(self, msg):
        now  = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{now}]  {msg}\n"
        self.log_entries.append(line)
        try:
            self.log_box.insert("end", line)
            self.log_box.see("end")
        except: pass

    def _clear_logs(self):
        self.log_entries.clear()
        self.log_box.delete("1.0","end")
        self._log("🗑️  Логи очищены")

    def _set_progress(self, val):
        try: self.progress.set(val); self.update_idletasks()
        except: pass

    def _reset_buttons(self):
        try:
            self.analyze_btn.configure(state="normal")
            self.upload_btn.configure(state="normal")
        except: pass


if __name__=="__main__":
    app = AnomalyApp()
    app.mainloop()
