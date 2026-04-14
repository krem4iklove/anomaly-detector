def detect_anomaly_type(row, normal_stats):
    types = []

    n_flows_mean = normal_stats.get('n_flows_mean', 35000)
    n_bytes_mean = normal_stats.get('n_bytes_mean', 2e9)
    dir_ratio_mean = normal_stats.get('dir_ratio_mean', 0.5)
    ports_mean = normal_stats.get('ports_mean', 400)
    duration_mean = normal_stats.get('duration_mean', 12)

    if row.get('n_flows', 0) > n_flows_mean * 5:
        types.append(('DDoS атака', row['n_flows'] / n_flows_mean))

    if row.get('dir_ratio_packets', 0.5) > 0.85:
        types.append(('Утечка данных', row['dir_ratio_packets']))

    if row.get('sum_n_dest_ports', 0) > ports_mean * 5:
        types.append(('Сканирование портов',
                      row['sum_n_dest_ports'] / ports_mean))

    if row.get('avg_duration', 12) > duration_mean * 8:
        types.append(('Туннелирование',
                      row['avg_duration'] / duration_mean))

    if row.get('n_bytes', 0) > n_bytes_mean * 10:
        types.append(('Аномальный объём данных',
                      row['n_bytes'] / n_bytes_mean))

    if row.get('tcp_udp_ratio_packets', 0.8) < 0.2:
        types.append(('UDP флуд',
                      1 - row['tcp_udp_ratio_packets']))

    if not types:
        types.append(('Неизвестная аномалия', 1.0))

    types.sort(key=lambda x: x[1], reverse=True)
    return types[0][0], types


def explain_anomaly(row, normal_stats):
    explanations = []

    n_flows_mean = normal_stats.get('n_flows_mean', 35000)
    n_bytes_mean = normal_stats.get('n_bytes_mean', 2e9)
    ports_mean = normal_stats.get('ports_mean', 400)
    duration_mean = normal_stats.get('duration_mean', 12)

    if row.get('n_flows', 0) > n_flows_mean:
        pct = (row['n_flows'] / n_flows_mean - 1) * 100
        explanations.append(f"• n_flows: +{pct:.0f}% от нормы")

    if row.get('n_bytes', 0) > n_bytes_mean:
        pct = (row['n_bytes'] / n_bytes_mean - 1) * 100
        explanations.append(f"• n_bytes: +{pct:.0f}% от нормы")

    if row.get('sum_n_dest_ports', 0) > ports_mean:
        pct = (row['sum_n_dest_ports'] / ports_mean - 1) * 100
        explanations.append(f"• dest_ports: +{pct:.0f}% от нормы")

    if row.get('avg_duration', 0) > duration_mean * 2:
        pct = (row['avg_duration'] / duration_mean - 1) * 100
        explanations.append(f"• avg_duration: +{pct:.0f}% от нормы")

    dir_ratio = row.get('dir_ratio_packets', 0.5)
    if dir_ratio > 0.8:
        explanations.append(
            f"• dir_ratio: {dir_ratio:.2f} (трафик исходящий)")

    tcp_ratio = row.get('tcp_udp_ratio_packets', 0.8)
    if tcp_ratio < 0.3:
        explanations.append(
            f"• tcp_udp_ratio: {tcp_ratio:.2f} (много UDP)")

    return explanations


def get_type_explanation(anomaly_type):
    explanations = {
        'DDoS атака':
            "📖 Как определено:\n"
            "n_flows превысил норму в 5+ раз.\n"
            "При DDoS сервер получает миллионы\n"
            "запросов одновременно.",

        'Утечка данных':
            "📖 Как определено:\n"
            "dir_ratio > 0.85 — более 85% трафика\n"
            "исходящий. Нормально: ~50/50.\n"
            "Кто-то сливает данные наружу.",

        'Сканирование портов':
            "📖 Как определено:\n"
            "sum_n_dest_ports превысил норму в 5+ раз.\n"
            "Хакер перебирает порты в поисках\n"
            "открытых уязвимостей.",

        'Туннелирование':
            "📖 Как определено:\n"
            "avg_duration в 8+ раз выше нормы.\n"
            "VPN туннели и скрытые каналы держат\n"
            "соединение открытым очень долго.",

        'UDP флуд':
            "📖 Как определено:\n"
            "tcp_udp_ratio < 0.2 — меньше 20% TCP.\n"
            "Нормальный трафик ~80% TCP.\n"
            "Резкий рост UDP подозрителен.",

        'Аномальный объём данных':
            "📖 Как определено:\n"
            "n_bytes в 10+ раз выше нормы.\n"
            "Аномально большой объём данных\n"
            "может означать утечку или атаку.",

        'Неизвестная аномалия':
            "📖 Как определено:\n"
            "Комбинация нескольких признаков\n"
            "отклоняется от нормы, но не\n"
            "соответствует известным паттернам."
    }
    return explanations.get(anomaly_type, "📖 Тип аномалии не определён")
