import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import subprocess
import tensorflow as tf
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from database import init_db, save_anomaly, get_last_anomalies, get_stats
from anomaly_types import detect_anomaly_type, explain_anomaly, get_type_explanation

from dotenv import load_dotenv
import os
load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")
MODELS_PATH = "/home/krem/Desktop/anomaly_detector/models/"
LOGS_PATH = "/home/krem/Desktop/anomaly_detector/logs/"

model_if = joblib.load(MODELS_PATH + "isolation_forest.pkl")
scaler = joblib.load(MODELS_PATH + "scaler.pkl")
autoencoder = tf.keras.models.load_model(MODELS_PATH + "autoencoder.keras")

FEATURES = ['n_flows', 'n_packets', 'n_bytes',
            'tcp_udp_ratio_packets', 'tcp_udp_ratio_bytes',
            'dir_ratio_packets', 'dir_ratio_bytes',
            'avg_duration', 'avg_ttl',
            'sum_n_dest_asn', 'sum_n_dest_ports', 'sum_n_dest_ip']

THRESHOLD = 0.1563

NORMAL_STATS = {
    'n_flows_mean': 35000,
    'n_bytes_mean': 2e9,
    'dir_ratio_mean': 0.5,
    'ports_mean': 400,
    'duration_mean': 12
}

init_db()


def pcap_to_df(pcap_path):
    result = subprocess.run(
        ['tshark', '-r', pcap_path, '-T', 'fields',
         '-e', 'frame.time_epoch',
         '-e', 'ip.src',
         '-e', 'ip.dst',
         '-e', 'tcp.srcport',
         '-e', 'tcp.dstport',
         '-e', 'udp.srcport',
         '-e', 'udp.dstport',
         '-e', 'frame.len',
         '-e', 'ip.proto',
         '-e', 'ip.ttl',
         '-E', 'header=y',
         '-E', 'separator=,'],
        capture_output=True, text=True
    )

    lines = result.stdout.strip().split('\n')
    data = []
    for line in lines[1:]:
        parts = line.split(',')
        if len(parts) >= 8:
            data.append(parts)

    df_raw = pd.DataFrame(data, columns=[
        'time', 'src_ip', 'dst_ip', 'tcp_sport', 'tcp_dport',
        'udp_sport', 'udp_dport', 'frame_len', 'proto', 'ttl'
    ])

    df_raw['frame_len'] = pd.to_numeric(
        df_raw['frame_len'], errors='coerce').fillna(0)
    df_raw['proto'] = pd.to_numeric(
        df_raw['proto'], errors='coerce').fillna(0)
    df_raw['ttl'] = pd.to_numeric(
        df_raw['ttl'], errors='coerce').fillna(0)
    df_raw['time'] = pd.to_numeric(
        df_raw['time'], errors='coerce').fillna(0)
    df_raw['dport'] = df_raw['tcp_dport'].where(
        df_raw['tcp_dport'] != '', df_raw['udp_dport'])
    df_raw['is_tcp'] = (df_raw['proto'] == 6).astype(float)

    df = pd.DataFrame({
        'n_flows': [len(df_raw)],
        'n_packets': [len(df_raw)],
        'n_bytes': [df_raw['frame_len'].sum()],
        'tcp_udp_ratio_packets': [df_raw['is_tcp'].mean()],
        'tcp_udp_ratio_bytes': [
            df_raw[df_raw['is_tcp'] == 1]['frame_len'].sum() /
            max(df_raw['frame_len'].sum(), 1)],
        'dir_ratio_packets': [0.5],
        'dir_ratio_bytes': [0.5],
        'avg_duration': [df_raw['time'].max() - df_raw['time'].min()],
        'avg_ttl': [df_raw['ttl'].mean()],
        'sum_n_dest_asn': [df_raw['dst_ip'].nunique()],
        'sum_n_dest_ports': [df_raw['dport'].nunique()],
        'sum_n_dest_ip': [df_raw['dst_ip'].nunique()]
    })

    return df, df_raw


async def analyze_df(df, update):
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        await update.message.reply_text(f"❌ Нет колонок: {missing}")
        return

    X = df[FEATURES].fillna(0)
    X_scaled = scaler.transform(X)

    pred_if = model_if.predict(X_scaled)
    X_pred = autoencoder.predict(X_scaled, verbose=0)
    rec_error = np.mean(np.power(X_scaled - X_pred, 2), axis=1)
    pred_ae = (rec_error > THRESHOLD).astype(int)

    anomaly_mask = (pred_if == -1) & (pred_ae == 1)
    both = anomaly_mask.sum()
    only_if = ((pred_if == -1) & (pred_ae == 0)).sum()
    only_ae = ((pred_if == 1) & (pred_ae == 1)).sum()
    total = len(df)

    if both > 0:
        anomaly_rows = df[anomaly_mask]
        scores = rec_error[anomaly_mask]

        for i, (idx, row) in enumerate(anomaly_rows.iterrows()):
            atype, all_types = detect_anomaly_type(
                row.to_dict(), NORMAL_STATS)
            save_anomaly(
                row.get('institution_id', 'unknown'),
                atype, row.to_dict(), float(scores[i])
            )

        worst_idx = scores.argmax()
        worst_row = anomaly_rows.iloc[worst_idx]
        worst_type, all_types = detect_anomaly_type(
            worst_row.to_dict(), NORMAL_STATS)
        explanations = explain_anomaly(
            worst_row.to_dict(), NORMAL_STATS)
        type_explanation = get_type_explanation(worst_type)

        msg = (
            f"🚨 АНОМАЛИИ ОБНАРУЖЕНЫ\n\n"
            f"📊 Проверено: {total} записей\n"
            f"🔴 Подтверждённые (IF+AE): {both}\n"
            f"🟡 Только IF: {only_if}\n"
            f"🔵 Только AE: {only_ae}\n"
            f"📈 Процент: {both/total*100:.2f}%\n\n"
            f"⚠️ Наиболее критичная:\n"
            f"Тип: {worst_type}\n\n"
            f"🔍 Признаки:\n"
        )
        msg += "\n".join(explanations) if explanations else "• Комплексная аномалия"
        msg += f"\n\n{type_explanation}"

        if len(all_types) > 1:
            msg += "\n\n📋 Все обнаруженные типы:\n"
            for atype, score in all_types:
                msg += f"• {atype}\n"

    else:
        msg = (
            f"✅ Трафик в норме\n\n"
            f"📊 Проверено: {total} записей\n"
            f"🟡 Подозрительных (IF): {only_if}\n"
            f"🔵 Подозрительных (AE): {only_ae}\n\n"
            f"📖 Обе модели не обнаружили\n"
            f"подтверждённых аномалий.\n"
            f"Трафик соответствует норме."
        )

    await update.message.reply_text(msg)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(
        ['Норма', 'Аномалии', 'Только IF', 'Только AE'],
        [total - both - only_if - only_ae, both, only_if, only_ae],
        color=['green', 'red', 'orange', 'blue']
    )
    axes[0].set_title('Результат анализа')
    axes[0].set_ylabel('Записей')

    axes[1].hist(rec_error, bins=50,
                 color='steelblue', edgecolor='white')
    axes[1].axvline(x=THRESHOLD, color='red',
                    linestyle='--', label=f'Порог: {THRESHOLD}')
    axes[1].set_title('Reconstruction Error')
    axes[1].set_xlabel('Ошибка')
    axes[1].legend()

    plt.tight_layout()
    chart_path = LOGS_PATH + "result.png"
    plt.savefig(chart_path)
    plt.close()

    await update.message.reply_photo(open(chart_path, 'rb'))


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🛡️ Anomaly Detector Bot\n\n"
        "Команды:\n"
        "/status — статус системы\n"
        "/last — последние 10 аномалий\n"
        "/stats — статистика\n"
        "/help — помощь\n\n"
        "📁 Поддерживаемые форматы: CSV, PCAP"
    )


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "✅ Система активна\n\n"
        "🤖 Модели:\n"
        "• Isolation Forest — готов\n"
        "• Autoencoder — готов\n\n"
        "📊 Порог аномалии: 0.1563\n"
        "🗄️ База данных: активна\n"
        "📁 Форматы: CSV, PCAP\n\n"
        "🔍 Типы аномалий:\n"
        "• DDoS атака\n"
        "• Утечка данных\n"
        "• Сканирование портов\n"
        "• Туннелирование\n"
        "• UDP флуд\n"
        "• Аномальный объём данных"
    )


async def last_anomalies(update: Update, context: ContextTypes.DEFAULT_TYPE):
    rows = get_last_anomalies(10)
    if not rows:
        await update.message.reply_text("📭 История аномалий пуста")
        return

    msg = "📋 Последние 10 аномалий:\n\n"
    for row in rows:
        timestamp, inst_id, atype, n_flows, n_bytes, score = row
        msg += (
            f"🕐 {timestamp}\n"
            f"🏢 Учреждение: {inst_id}\n"
            f"⚠️ Тип: {atype}\n"
            f"📊 n_flows: {int(n_flows):,}\n"
            f"💾 n_bytes: {int(n_bytes):,}\n"
            f"──────────────\n"
        )
    await update.message.reply_text(msg)


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    total, by_type, today = get_stats()
    msg = (
        f"📊 Статистика системы\n\n"
        f"🔢 Всего аномалий: {total}\n"
        f"📅 Сегодня: {today}\n\n"
        f"По типам:\n"
    )
    for atype, count in by_type:
        msg += f"• {atype}: {count}\n"
    await update.message.reply_text(msg)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    file_name = update.message.document.file_name.lower()
    await update.message.reply_text("📥 Файл получен, анализирую...")

    file = await context.bot.get_file(update.message.document.file_id)

    if file_name.endswith('.pcap'):
        pcap_path = LOGS_PATH + "uploaded.pcap"
        await file.download_to_drive(pcap_path)
        await update.message.reply_text(
            "🔄 PCAP обнаружен, конвертирую в CSV...")

        try:
            df, df_raw = pcap_to_df(pcap_path)
            csv_path = LOGS_PATH + "converted.csv"
            df.to_csv(csv_path, index=False)

            await update.message.reply_text(
                f"✅ PCAP конвертирован!\n\n"
                f"📦 Пакетов: {len(df_raw):,}\n"
                f"💾 Объём: {df_raw['frame_len'].sum()/1024/1024:.2f} МБ\n"
                f"🌐 Уникальных IP: {df_raw['dst_ip'].nunique()}\n"
                f"🔌 Уникальных портов: {df_raw['dport'].nunique()}\n\n"
                f"🔍 Запускаю анализ..."
            )

        except Exception as e:
            await update.message.reply_text(
                f"❌ Ошибка конвертации: {str(e)}")
            return

    elif file_name.endswith('.csv'):
        csv_path = LOGS_PATH + "uploaded.csv"
        await file.download_to_drive(csv_path)
        df = pd.read_csv(csv_path)

    else:
        await update.message.reply_text(
            "❌ Поддерживаются только .pcap и .csv файлы")
        return

    try:
        await analyze_df(df, update)
    except Exception as e:
        await update.message.reply_text(f"❌ Ошибка анализа: {str(e)}")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📖 Как использовать:\n\n"
        "Отправьте боту:\n"
        "• .pcap — захваченный трафик\n"
        "• .csv — готовые flow данные\n\n"
        "Бот автоматически:\n"
        "1. Конвертирует PCAP → CSV\n"
        "2. Анализирует через IF + AE\n"
        "3. Определяет тип аномалии\n"
        "4. Объясняет как определил\n"
        "5. Сохраняет в базу данных\n\n"
        "Команды:\n"
        "/last — история аномалий\n"
        "/stats — статистика по типам\n"
        "/status — статус системы"
    )


def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("last", last_anomalies))
    app.add_handler(CommandHandler("stats", stats_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    print("Бот запущен!")
    app.run_polling()


if __name__ == "__main__":
    main()
