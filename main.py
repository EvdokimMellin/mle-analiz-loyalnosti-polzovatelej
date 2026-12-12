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
    print(f'Профилей: {len(processor.profile_filtered)}.')
    
    print('\nАнализ Retention...')
    retention = processor.analyze_retention()
    print(f'Общий Retention: {retention["overall"]:.2%}')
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
    
    print('\nКорреляционный анализ (phi_k)')
    corr = processor.analyze_correlation()
    print('Связь признаков с количеством заказов:')
    print(corr.to_string())
    
if __name__ == "__main__":
    main()