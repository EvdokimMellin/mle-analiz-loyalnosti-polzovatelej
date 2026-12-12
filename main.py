from src.processing import DataProcessor 

def main ():
    print('Инициализация...')
    processor = DataProcessor()
    
    print('Загрузка данных...')
    processor.load_data()
    print(f'Загружено {len(processor.df)} строк.')
    
    print('Конвертация валют...')
    processor.currency_optimization('data/final_tickets_tenge_df.csv')
    
    print('Предобработка...')
    df_clean, deleted = processor.data_preparation()
    print(f'Осталось: {len(df_clean)} строк. Удалено: {deleted}.')
    
    print('Создание профилей...')
    processor.create_profile()
    total_users = len(processor.profile_filtered)
    print(f'Профилей: {total_users}.')
    
    print('\nАнализ Retention...')
    retention = processor.analyze_retention()
    overall_ret = retention['overall']
    print(f'Общий Retention: {overall_ret:.2%}')
    print('\nПо устройствам:')
    print(retention['by_device'].to_string(index=False))
    print('\nТоп-3 мероприятия по возврату:')
    print(retention['by_event'].sort_values('return_rate', ascending=False).head(3).to_string(index=False))
    
    print('\nПроверка гипотез...')
    hypotheses = processor.check_hypotheses()
    print(f'Гипотеза 1 (спорт > концерты): {hypotheses["hypothesis_1"]["is_confirmed"]}')
    print(f'   (Спорт: {hypotheses["hypothesis_1"]["sport_ret"]:.2%}, Концерты: {hypotheses["hypothesis_1"]["concert_ret"]:.2%})')
    print(f'Гипотеза 2 (размер региона влияет): {hypotheses["hypothesis_2"]["is_confirmed"]}')
    print(f'   (Корреляция: {hypotheses["hypothesis_2"]["correlation"]:.2f})')
    
    print('\nАнализ влияния дня недели превой покупки на возврат...')
    dow = processor.analyze_dow()
    print('Возврат по дням недли:')
    print(dow)
    
    print('\nКорреляционный анализ (phi_k)')
    corr = processor.analyze_correlation()
    print('Связь признаков с количеством заказов:')
    print(corr.to_string())
    
    print('\nОтчет по исследованию:')
    print(f'1. В выборке {total_users} пользователей. Общая доля возврата: {overall_ret:.2%}.')
    
    desktop_ret = retention['by_device'][retention['by_device']['device'] == 'desktop']['return_rate'].values[0]
    mobile_ret = retention['by_device'][retention['by_device']['device'] == 'mobile']['return_rate'].values[0]
    better_device = 'десктопов' if desktop_ret > mobile_ret else 'мобильных устройств'
    print(f'2. Пользователи {better_device} возвращаются чаще (десктопы: {desktop_ret:.2%}, мобильные: {mobile_ret:.2%}).')
    
    top_events = retention['by_event'].sort_values('return_rate', ascending=False)
    best_event = top_events.iloc[0]
    worst_event = top_events.iloc[-1]
    print(f'3. Лидер по удержанию: "{best_event["event"]}" ({best_event["return_rate"]:.2%}). Худший результат: "{worst_event["event"]}" ({worst_event["return_rate"]:.2%}).')
    
    best_day = dow.loc[dow['return_rate'].idxmax()]
    worst_day = dow.loc[dow['return_rate'].idxmin()]
    diff_dow = best_day['return_rate'] - worst_day['return_rate']
    dow_influence = 'влияет' if diff_dow > 0.01 else 'не влияет'
    print(f'4. День недели {dow_influence} на возврат (разница между лучшим и худшим днем: {diff_dow:.2%}).')
    
    region_influence = 'влияет' if hypotheses["hypothesis_2"]["is_confirmed"] else 'не влияет'
    print(f'5. Размер региона {region_influence} на возврат (Корреляция: {hypotheses["hypothesis_2"]["correlation"]:.2f}).')
    
    
    
if __name__ == '__main__':
    main()