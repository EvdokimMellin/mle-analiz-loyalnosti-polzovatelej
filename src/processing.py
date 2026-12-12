import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from phik import phik_matrix

class DataProcessor:
    def __init__(self):
        
        load_dotenv()
        
        self.db_config = {
            'user': os.getenv('DB_USER'), # имя пользователя
            'pwd': os.getenv('DB_PWD'), # пароль
            'host': os.getenv('DB_HOST'), #хост
            'port': os.getenv('DB_PORT'), # порт подключения
            'db': os.getenv('DB_NAME') # название базы данных
            }
        self.connection_string = 'postgresql+psycopg2://{}:{}@{}:{}/{}'.format(
            self.db_config['user'],
            self.db_config['pwd'],
            self.db_config['host'],
            self.db_config['port'],
            self.db_config['db'],
        )
        self.engine = create_engine(self.connection_string)
        
        self.df = None
        self.profile = None
        self.profile_filtered = None
        
    def load_data(self):
        query = '''
            WITH set_config_precode AS (
                SELECT set_config('synchronize_seqscans', 'off', true)
            )
            SELECT 
                p.user_id,
                p.device_type_canonical,
                p.order_id,
                p.created_dt_msk AS order_dt,
                p.created_ts_msk AS order_ts,
                p.currency_code,
                p.revenue,
                p.tickets_count,
                p.created_dt_msk::date - LAG(p.created_dt_msk::date) OVER (PARTITION BY p.user_id ORDER BY p.created_dt_msk) AS days_since_prev,
                p.event_id,
                e.event_name_code AS event_name,
                e.event_type_main,
                p.service_name,
                r.region_name,
                c.city_name
            FROM afisha.purchases AS p
            JOIN afisha.events AS e USING (event_id)
            JOIN afisha.city AS c USING (city_id)
            JOIN afisha.regions AS r USING (region_id)
            WHERE p.device_type_canonical IN ('mobile', 'desktop')
            AND e.event_type_main != 'фильм'
            ORDER BY p.user_id
        '''
        self.df = pd.read_sql_query(query, con=self.engine)
        return self.df
    
    def currency_optimization(self, currency_data): #Из прочей предобработки выделил эту функцию на случай работы с данными,
        curr = pd.read_csv(currency_data)           #где есть и другие валюты, кроме рублей и тенге. Путь к датасету передается при вызове в currency_data
        curr['data'] = pd.to_datetime(curr['data'])
        
        cols_to_drop = ['data', 'curs', 'cdx']                                                              #Подразумевается возможность вызывать функцию многократно, а значит, между итерациями нужно почистить
        self.df = self.df.drop(columns=[c for c in cols_to_drop if c in self.df.columns], errors='ignore')  #колонки появившиеся в прошлых итерациях, иначе merge будет добавлять к столбцам суффиксы
                                                                                                            #и логика сломается
        self.df = self.df.merge(curr, left_on='order_dt', right_on='data')
        conditions = [
            self.df['currency_code'] == 'rub',
            self.df['currency_code'] == self.df['cdx']
        ]
        choices = [
            self.df['revenue'],
            (self.df['revenue'] / 100) * self.df['curs']
        ]

        new_revenue = np.select(conditions, choices, default=np.nan)
        
        if 'revenue_rub' not in self.df.columns:
            self.df['revenue_rub'] = new_revenue # Если столбца нет, значит это первая итерация. Создаем столбец и заполняем значениями: 
        else:                                    # как есть, если currency_code - rub, по курсу, если он соответствует валюте из рассматриваемого датасета, и nan, если ни то, ни другое                   
            self.df['revenue_rub'] = np.where(
                pd.notna(new_revenue),          
                new_revenue,            
                self.df['revenue_rub']           # Если столбец есть и значение в нем не соответствует рассматриваемым валютам, то не трогаем его
            )
        
    def data_preparation(self):
        initial_rows = self.df.shape[0]
        
        self.df = self.df.drop_duplicates(subset=['user_id', 'order_ts', 'event_id', 'revenue'], keep='first') # Удаляю неявные дубликаты
        
        self.df['tickets_count'] = self.df['tickets_count'].astype('int32') # Оптимизирую тип данных количества билетов
        self.df = self.df[self.df['revenue_rub'] >= 0] # Убираю аномалии с отрицательной выручкой
        self.df = self.df[self.df['revenue_rub'] <= self.df['revenue_rub'].quantile(0.99)] # Убираю аномальные правые выбросы
        
        deleted_rows = initial_rows - self.df.shape[0]
        return self.df, deleted_rows
    
    def create_profile(self):
        df_sorted = self.df.sort_values(by=['user_id', 'order_ts'])
        self.profile = df_sorted.groupby('user_id').agg(
            first_order_dt=('order_dt', 'min'),
            last_order_dt=('order_dt', 'max'),
            first_device=('device_type_canonical', 'first'),
            first_region=('region_name', 'first'),
            first_event=('event_type_main', 'first'),
            total_orders=('order_id', 'nunique'),
            avg_revenue=('revenue_rub', 'mean'),
            avg_days_between=('days_since_prev', 'mean')
        )
        self.profile['is_two'] = self.profile['total_orders'] >= 2
        
        q99_orders = self.profile['total_orders'].quantile(0.99)
        self.profile_filtered = self.profile[self.profile['total_orders'] <= q99_orders]
        return self.profile_filtered

    def analyze_retention(self):
        if self.profile_filtered is None:
            self.create_profile()

        overall_ret = self.profile_filtered['is_two'].mean()
        
        device_ret = self.profile_filtered.groupby('first_device')['is_two'].mean().reset_index()
        device_ret.columns = ['device', 'return_rate']
        
        event_ret = self.profile_filtered.groupby('first_event')['is_two'].mean().reset_index()
        event_ret.columns = ['event', 'return_rate']
        
        top_10_regions = self.profile_filtered['first_region'].value_counts().head(10).index
        region_ret = (
            self.profile_filtered[self.profile_filtered['first_region'].isin(top_10_regions)]
            .groupby('first_region')['is_two']
            .mean()
            .reset_index()
        )
        region_ret.columns = ['region', 'return_rate']
        
        return {
            'overall': overall_ret,
            'by_device': device_ret,
            'by_event': event_ret,
            'by_region': region_ret
        }

    def check_hypotheses(self):
        if self.profile_filtered is None:
            self.create_profile()
            
        results = {}
        
        sport_ret = self.profile_filtered[self.profile_filtered['first_event'] == 'спорт']['is_two'].mean()
        concert_ret = self.profile_filtered[self.profile_filtered['first_event'] == 'концерты']['is_two'].mean()
        results['hypothesis_1'] = {
            'sport_ret': sport_ret,
            'concert_ret': concert_ret,
            'is_confirmed': sport_ret > concert_ret
        }
        
        region_stats = self.profile_filtered.groupby('first_region').agg(
            user_count=('total_orders', 'count'),
            return_rate=('is_two', 'mean')
        ).reset_index()
        
        corr = region_stats['user_count'].corr(region_stats['return_rate'])
        results['hypothesis_2'] = {
            'correlation': corr,
            'is_confirmed': corr > 0.3 
        }
        
        return results
    
    def analyze_dow(self): 
        if self.profile_filtered is None:
            self.create_profile()
            
        df_profile = self.profile_filtered.copy()

        df_profile['day_of_week'] = df_profile['first_order_dt'].dt.day_name()

        days_ru = {
            'Monday': 'Понедельник', 'Tuesday': 'Вторник', 'Wednesday': 'Среда',
            'Thursday': 'Четверг', 'Friday': 'Пятница', 'Saturday': 'Суббота', 'Sunday': 'Воскресенье'
        }
        
        df_profile['day_of_week'] = df_profile['day_of_week'].map(days_ru)
        
        day_stats = df_profile.groupby('day_of_week').agg(
            total_users=('total_orders', 'count'), 
            return_rate=('is_two', 'mean')
        ).reset_index()
        
        day_order = ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье']
        day_stats['day_of_week'] = pd.Categorical(day_stats['day_of_week'], categories=day_order, ordered=True)
        day_stats = day_stats.sort_values('day_of_week')
        
        return day_stats
    
    def analyze_correlation(self):
        if self.profile_filtered is None:
            self.create_profile()
        cols_for_corr = ['first_device', 'first_region', 'first_event', 'avg_revenue', 'avg_days_between']
        
        df_corr = self.profile_filtered.copy()
        df_corr['orders_segment'] = pd.cut(
            df_corr['total_orders'], 
            bins=[0, 1, 2, 4, float('inf')], 
            labels=['1 заказ', '2 заказа', '3-4 заказа', '5+ заказов']
        )
        
        phik_corr = df_corr[cols_for_corr + ['orders_segment']].phik_matrix(
            interval_cols=['avg_revenue', 'avg_days_between']
        )
        
        target_corr = phik_corr.loc[['orders_segment']].drop(columns=['orders_segment']).T
        target_corr = target_corr.sort_values(by='orders_segment', ascending=False)
        
        return target_corr