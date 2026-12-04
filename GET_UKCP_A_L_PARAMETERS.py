import os
import re
import sys
import numpy as np
import pandas as pd
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import scipy.stats
from scipy.stats import skew, pearsonr
from scipy import stats
import scipy
import scipy.interpolate
import scipy.optimize
import numba
from scipy.spatial import cKDTree
from netCDF4 import Dataset,num2date
import glob
import calendar
import geopandas as gpd
import matplotlib.pyplot as plt
import itertools




def prepare_point_timeseries(df, season_definitions, completeness_threshold, durations, outlier_method,maximum_relative_difference, maximum_alterations):
    """
    Prepare point timeseries for analysis.

    Steps are: (1) subset on reference calculation period, (2) define seasons for grouping, (3) applying any trimming
    or clipping to reduce the influence of outliers, and (4) aggregating timeseries to required durations.

    """
    df.index = pd.to_datetime(df.index,format = '%Y-%m-%d %H:%M:%S')
    # Check valid or nan  # TODO: Revisit if this function gets used for non-precipitation variables
    df.loc[df['value'] < 0.0] = np.nan

    df['season'] = df.index.month.map(season_definitions)
    df['season_uid'] = df['season'].ne(df['season'].shift()).cumsum()

    if df['value'].isnull().any():
        df['season_count'] = df.groupby('season_uid')['value'].transform('count')
        df['season_size'] = df.groupby('season_uid')['value'].transform('size')
        df['season_size'] = df.groupby('season')['season_size'].transform('median')
        df['completeness'] = df['season_count'] / df['season_size'] * 100.0
        df['completeness'] = np.where(df['completeness'] > 100.0, 100.0, df['completeness'])
        df.loc[df['completeness'] < completeness_threshold, 'value'] = np.nan
        df = df.loc[:, ['season', 'value']]

    if outlier_method == 'trim':
        df['value'] = df.groupby('season')['value'].transform(
            trim_array(maximum_relative_difference, maximum_alterations)
        )
    elif outlier_method == 'clip':
        df['value'] = df.groupby('season')['value'].transform(
            clip_array(maximum_relative_difference, maximum_alterations)
        )

    
    if not isinstance(df.index, pd.PeriodIndex):
        datetime_difference = df.index[1] - df.index[0]
    else:
        datetime_difference = df.index[1].to_timestamp() - df.index[0].to_timestamp()
    timestep_length = int(datetime_difference.days * 24) + int(datetime_difference.seconds / 3600)  # hours
    period = str(timestep_length) + 'H'  # TODO: Sort out sub-hourly timestep
    if not isinstance(df.index, pd.PeriodIndex):
        df = df.to_period(period)

    duration_hours = []
    for duration in durations:
        duration_units = duration[-1]
        if duration_units == 'H':
            duration_hours.append(int(duration[:-1]))
        elif duration_units == 'D':
            duration_hours.append(int(duration[:-1]) * 24)
        elif duration_units == 'M':
            duration_hours.append(31 * 24)
    duration_hours = np.asarray(duration_hours)
    sorted_durations = np.asarray(durations)[np.argsort(duration_hours)]

    # Aggregate timeseries to required durations
    dfs = {}
    for duration in sorted_durations:
        # resample_code = str(int(duration)) + 'H'  # TODO: Check/add sub-hourly
        resample_code = duration
        duration_units = duration[-1]
        if duration_units == 'H':
            duration_hours = int(duration[:-1])
        elif duration_units == 'D':
            duration_hours = int(duration[:-1]) * 24
        elif duration_units == 'M':
            duration_hours = 31 * 24

        if duration_hours > 24:
            duration_days = int(duration_hours / 24)

            if '24H' in durations:
                df1 = dfs['24H'].copy()
            elif '1D' in durations:
                df1 = dfs['1D'].copy()

            n_groups = int(np.ceil(31 / duration_days))
            df1['group'] = -1
            for group in range(n_groups):
                if duration_units != 'M':
                    df1['group'] = np.where(df1.index.day >= group * duration_days + 1, group, df1['group'])
                else:
                    df1['group'] = 0

            df1 = df1.groupby([df1.index.year, df1.index.month, 'group'])['value'].agg(['sum', 'count'])
            if df1.index.names[0] == 'datetime':  # !221025 - for dfs coming from shuffling (fitting delta)
                df1.index.rename(['level_0', 'level_1', 'group'], inplace=True)
            df1.reset_index(inplace=True)
            df1['day'] = df1['group'] * duration_days + 1
            df1.rename(columns={'level_0': 'year', 'level_1': 'month'}, inplace=True)
            df1['datetime'] = pd.to_datetime(df1[['year', 'month', 'day']])
            df1.drop(columns=['year', 'month', 'day', 'group'], inplace=True)
            df1.set_index('datetime', inplace=True)
            # print(df1)
        else:
            df1 = df['value'].resample(resample_code, closed='left', label='left').agg(['sum', 'count'])

        # Remove data below a duration-dependent completeness
        if duration_hours <= 24:  # TODO: Remove hardcoding of timestep requiring complete data and completeness threshold?
            expected_count = int(duration_hours / timestep_length)
        else:
            expected_count = ((duration_hours / timestep_length) / 24) * 0.9  
        df1.rename(columns={'sum': 'value'}, inplace=True)
        df1.loc[df1['count'] < expected_count, 'value'] = np.nan
        df1.drop(columns=['count'], inplace=True)
        df1.sort_index(inplace=True)

        df1['season'] = df1.index.month.map(season_definitions)

        dfs[duration] = df1
        dfs[duration] = dfs[duration][dfs[duration]['value'].notnull()]

    return dfs


def trim_array(max_relative_difference, max_removals):
    def f(x):
        y = x.copy()
        removals = 0
        while True:
            y_max = np.max(y)
            y_max_count = np.sum(y == y_max)
            y_next_largest = np.max(y[y < y_max])
            if y_max / y_next_largest > max_relative_difference:
                if removals + y_max_count <= max_removals:
                    y = y[y < y_max]
                    removals += y_max_count
                else:
                    break
            else:
                break
        return y  # , removals
    return f


def clip_array(max_relative_difference, max_clips):
    # - assuming working with zero-bounded values
    def f(x):
        y = x.copy()
        clips = 0
        clip_flag = -999
        while True:
            y_max = np.max(y)
            y_max_count = np.sum(y == y_max)
            y_next_largest = np.max(y[y < y_max])
            if y_max / y_next_largest > max_relative_difference:
                if clips + y_max_count <= max_clips:
                    y[y == y_max] = clip_flag
                    clips += y_max_count
                else:
                    break
            else:
                break
        y[y == clip_flag] = np.max(y)
        return y  # , clips
    return f


def nested_dictionary_to_dataframe(wet_threshold,GAUGE_COUNT):
    
    dc = {1: {'weight': 3.0, 'duration': '1H', 'name': 'variance'},
    2: {'weight': 3.0, 'duration': '1H', 'name': 'skewness'},
    3: {'weight': 5.0, 'duration': '1H', 'name': 'probability_dry', 'threshold': wet_threshold},
    4: {'weight': 5.0, 'duration': '24H', 'name': 'mean'},
    5: {'weight': 2.0, 'duration': '24H', 'name': 'variance'},
    6: {'weight': 2.0, 'duration': '24H', 'name': 'skewness'},
    7: {'weight': 6.0, 'duration': '24H', 'name': 'probability_dry', 'threshold': wet_threshold},
    8: {'weight': 3.0, 'duration': '24H', 'name': 'autocorrelation', 'lag': 1},
    9: {'weight': 6/GAUGE_COUNT, 'duration': '1H', 'name': 'cross-correlation', 'lag': 0},
    10: {'weight': 3.0, 'duration': '72H', 'name': 'variance'},
    11: {'weight': 0.0, 'duration': '1M', 'name': 'variance'}}

    id_name = 'statistic_id'
    non_id_columns = ['name', 'duration', 'lag', 'threshold', 'weight']
    ids = sorted(list(dc.keys()))
    data = {}
    for non_id_column in non_id_columns:
        data[non_id_column] = []
        for id_ in ids:
            values = dc[id_]
            data[non_id_column].append(values[non_id_column] if non_id_column in values.keys() else 'NA')
    dc1 = {}
    dc1[id_name] = ids
    for non_id_column in non_id_columns:
        dc1[non_id_column] = data[non_id_column]
    df = pd.DataFrame(dc1)
    return df



def GetMonthStats(ListofDFs,NUM,wet_threshold,GAUGE_COUNT):
    '''
    This function requires outputs from the functions prepare_spatial_timeseries 
    and nested_dictionary_to_dataframe
    '''
    statistic_definitions = nested_dictionary_to_dataframe(wet_threshold,GAUGE_COUNT)
    statistic_definitions[statistic_definitions['duration']=='1H'].name
    statistic_definitions[statistic_definitions['duration']=='24H'].name
    statistic_definitions[statistic_definitions['duration']=='72H'].name
    statistic_definitions[statistic_definitions['duration']=='1M'].name
    statistic_definitions2 = statistic_definitions.drop(statistic_definitions[(statistic_definitions.name =='cross-correlation')].index)
    
    ListofDFs['1H']['Month'] = [ListofDFs['1H'].index[i].month for i in np.arange(0,ListofDFs['1H'].shape[0],1)]
    ListofDFs['1H']['Year'] = [ListofDFs['1H'].index[i].year for i in np.arange(0,ListofDFs['1H'].shape[0],1)]

    ListofDFs['24H']['Month'] = [ListofDFs['24H'].index[i].month for i in np.arange(0,ListofDFs['24H'].shape[0],1)]
    ListofDFs['24H']['Year'] = [ListofDFs['24H'].index[i].year for i in np.arange(0,ListofDFs['24H'].shape[0],1)]

    ListofDFs['72H']['Month'] = [ListofDFs['72H'].index[i].month for i in np.arange(0,ListofDFs['72H'].shape[0],1)]
    ListofDFs['72H']['Year'] = [ListofDFs['72H'].index[i].year for i in np.arange(0,ListofDFs['72H'].shape[0],1)]

    ListofDFs['1M']['Month'] = [ListofDFs['1M'].index[i].month for i in np.arange(0,ListofDFs['1M'].shape[0],1)]
    ListofDFs['1M']['Year'] = [ListofDFs['1M'].index[i].year for i in np.arange(0,ListofDFs['1M'].shape[0],1)]

    VAR_1H = [np.nanvar(ListofDFs['1H']['value'][ListofDFs['1H']['Month']==i]) for i in range(1,13)]
    SKEW_1H = [skew(ListofDFs['1H']['value'][ListofDFs['1H']['Month'] == i]) for i in range(1, 13)]
    PROB_1H = [len(ListofDFs['1H']['value'][(ListofDFs['1H']['Month'] == i) & (ListofDFs['1H']['value'] < wet_threshold)].values)/len(ListofDFs['1H']['value'][ListofDFs['1H']['Month']==i]) for i in range(1,13)]
    MEAN_24H = [np.nanmean(ListofDFs['24H']['value'][ListofDFs['24H']['Month']==i]) for i in range(1,13)]
    VAR_24H = [np.nanvar(ListofDFs['24H']['value'][ListofDFs['24H']['Month']==i]) for i in range(1,13)]
    SKEW_24H = [skew(ListofDFs['24H']['value'][ListofDFs['24H']['Month'] == i]) for i in range(1, 13)]
    PROB_24H = [len(ListofDFs['24H']['value'][(ListofDFs['24H']['Month'] == i) & (ListofDFs['24H']['value'] < wet_threshold)].values)/len(ListofDFs['24H']['value'][ListofDFs['24H']['Month']==i]) for i in range(1,13)]

    def getacf(MONTHNUM):
        df=pd.DataFrame({'x': ListofDFs['24H']['value'][ListofDFs['24H']['Month']==MONTHNUM], 'x_lag': ListofDFs['24H']['value'][ListofDFs['24H']['Month']==MONTHNUM].shift(1)})
        df.dropna(inplace=True)
        acf,pval = scipy.stats.pearsonr(df['x'], df['x_lag'])
        return acf
 
    ACF_24H=[getacf(i) for i in range(1,13)]
    VAR_72H = [np.nanvar(ListofDFs['72H']['value'][ListofDFs['72H']['Month']==i]) for i in range(1,13)]
    VAR_1M = [np.nanvar(ListofDFs['1M']['value'][ListofDFs['1M']['Month']==i]) for i in range(1,13)]

    # standardization of the statistics
    STAN_VAR_1H = np.mean([np.nanvar(ListofDFs['1H']['value'][ListofDFs['1H']['Year']==i]) for i in np.unique(ListofDFs['1H']['Year'])])
    STAN_SKEW_1H = np.mean([skew(ListofDFs['1H']['value'][ListofDFs['1H']['Year']==i], nan_policy='omit') for i in np.unique(ListofDFs['1H']['Year'])])
    STAN_MEAN_24H = np.mean([np.nanmean(ListofDFs['24H']['value'][ListofDFs['24H']['Year']==i]) for i in np.arange(min(ListofDFs['24H']['Year']),max(ListofDFs['24H']['Year'])+1,1)])
    STAN_VAR_24H = np.mean([np.nanvar(ListofDFs['24H']['value'][ListofDFs['24H']['Year']==i]) for i in np.unique(ListofDFs['24H']['Year'])])
    STAN_SKEW_24H = np.mean([skew(ListofDFs['24H']['value'][ListofDFs['24H']['Year']==i], nan_policy='omit') for i in np.unique(ListofDFs['24H']['Year'])])
    STAN_VAR_72H = np.mean([np.nanvar(ListofDFs['72H']['value'][ListofDFs['72H']['Year']==i]) for i in np.unique(ListofDFs['72H']['Year'])])
    STAN_VAR_1M = np.mean([np.nanvar(ListofDFs['1M']['value'][ListofDFs['1M']['Year']==i]) for i in np.unique(ListofDFs['1M']['Year'])])

    STAT =  pd.DataFrame({'point_id':NUM+1,'statistic_id':np.repeat(statistic_definitions2['statistic_id'],12),
       'name':np.repeat(statistic_definitions2['name'],12),
       'duration':np.repeat(statistic_definitions2['duration'],12),
       'month':np.tile(range(1,13),statistic_definitions2.shape[0]),
       'value':np.concatenate((VAR_1H,SKEW_1H,PROB_1H,MEAN_24H,VAR_24H,SKEW_24H,PROB_24H,ACF_24H,VAR_72H,VAR_1M)),
       'weight':np.repeat(statistic_definitions2['weight'],12),
       'gs':np.concatenate((np.repeat(STAN_VAR_1H,12),np.repeat(STAN_SKEW_1H,12),np.repeat(1,12),np.repeat(STAN_MEAN_24H,12),np.repeat(STAN_VAR_24H,12),
            np.repeat(STAN_SKEW_24H,12),np.repeat(1,24),np.repeat(STAN_VAR_72H,12),np.repeat(STAN_VAR_1M,12))),
       'phi':np.tile(np.array(MEAN_24H)/3,statistic_definitions2.shape[0]),'point_id2':pd.NA,'distance':pd.NA,'phi2':pd.NA})

    STAT.loc[STAT['name'].str.contains('autocorrelation'), 'lag'] = 1
    STAT.loc[STAT['name'].str.contains('probability_dry'), 'threshold'] = wet_threshold
    return STAT


def GetPooledMonthStats(ListofDFs,wet_threshold,GAUGE_COUNT):
    statistic_definitions = nested_dictionary_to_dataframe(wet_threshold,GAUGE_COUNT)
    statistic_definitions[statistic_definitions['duration']=='1H'].name
    statistic_definitions[statistic_definitions['duration']=='24H'].name
    statistic_definitions[statistic_definitions['duration']=='72H'].name
    statistic_definitions[statistic_definitions['duration']=='1M'].name
    statistic_definitions2 = statistic_definitions.drop(statistic_definitions[(statistic_definitions.name =='cross-correlation')].index)

    for i in np.arange(0,len(ListofDFs),1):
        ListofDFs [i]['1H']['Month'] = [ListofDFs [i]['1H'].index[j].month for j in np.arange(0,ListofDFs [i]['1H'].shape[0],1)]
        ListofDFs [i]['1H']['Year'] = [ListofDFs [i]['1H'].index[j].year for j in np.arange(0,ListofDFs [i]['1H'].shape[0],1)]
        ListofDFs [i]['24H']['Month'] = [ListofDFs [i]['24H'].index[j].month for j in np.arange(0,ListofDFs [i]['24H'].shape[0],1)]
        ListofDFs [i]['24H']['Year'] = [ListofDFs [i]['24H'].index[j].year for j in np.arange(0,ListofDFs [i]['24H'].shape[0],1)]
        ListofDFs [i]['72H']['Month'] = [ListofDFs [i]['72H'].index[j].month for j in np.arange(0,ListofDFs [i]['72H'].shape[0],1)]
        ListofDFs [i]['72H']['Year'] = [ListofDFs [i]['72H'].index[j].year for j in np.arange(0,ListofDFs [i]['72H'].shape[0],1)]
        ListofDFs [i]['1M']['Month'] = [ListofDFs [i]['1M'].index[j].month for j in np.arange(0,ListofDFs [i]['1M'].shape[0],1)]
        ListofDFs [i]['1M']['Year'] = [ListofDFs [i]['1M'].index[j].year for j in np.arange(0,ListofDFs [i]['1M'].shape[0],1)]

    ScaledList_Daily = []
    for L in np.arange(0,len(ListofDFs),1):
        means = [np.nanmean(ListofDFs [L]['24H']['value'][ListofDFs [L]['24H']['Month']==i]) for i in range(1,13)] 
        Scaled = [ListofDFs [L]['24H']['value'][ListofDFs [L]['24H']['Month']==i]*(3/np.array(means)[i-1]) for i in np.arange(1,13,1)]
        ScaledList_Daily.append(Scaled)
    
    MONLIST = [pd.concat([ScaledList_Daily[u][j] for u in np.arange(0,len(ScaledList_Daily),1)],axis=0) for j in np.arange(0,12,1)]
    MEAN_24H = [np.nanmean(MONLIST[i]) for i in np.arange(0,12,1)]
    VAR_24H = [np.nanvar(MONLIST[i]) for i in np.arange(0,12,1)]
    SKEW_24H = [skew(MONLIST[i]) for i in np.arange(0,12,1)]
    PROB_24H = [len(MONLIST[i].values[MONLIST[i].values<0.2])/len(MONLIST[i].values) for i in np.arange(0,12,1)]

    def getacf(MONTHNUM): 
        df=pd.DataFrame({'x': MONLIST[MONTHNUM], 'x_lag': MONLIST[MONTHNUM].shift(1)})
        df.dropna(inplace=True)
        acf,pval = scipy.stats.pearsonr(df['x'], df['x_lag'])
        return acf
    
    ACF_24H=[getacf(i) for i in range(0,12)]
    ScaledList_Hourly,ScaledList_72H,ScaledList_1M = [[] for i in range(3)]
    for L in np.arange(0,len(ListofDFs),1): 
        means2 = [np.nanmean(ListofDFs [L]['24H']['value'][ListofDFs [L]['24H']['Month']==i]) for i in range(1,13)] 
        Scaled2 = [ListofDFs [L]['1H']['value'][ListofDFs [L]['1H']['Month']==i]*(3/np.array(means2)[i-1]) for i in np.arange(1,13,1)]
        Scaled3 = [ListofDFs [L]['72H']['value'][ListofDFs [L]['72H']['Month']==i]*(3/np.array(means2)[i-1]) for i in np.arange(1,13,1)]
        Scaled4 = [ListofDFs [L]['1M']['value'][ListofDFs [L]['1M']['Month']==i]*(3/np.array(means2)[i-1]) for i in np.arange(1,13,1)]
        ScaledList_Hourly.append(Scaled2)
        ScaledList_72H.append(Scaled3)
        ScaledList_1M.append(Scaled4)
    
    MONLIST_HR = [pd.concat([ScaledList_Hourly[u][j] for u in np.arange(0,len(ScaledList_Hourly),1)],axis=0) for j in np.arange(0,12,1)]
    MONLIST_72H = [pd.concat([ScaledList_72H[u][j] for u in np.arange(0,len(ScaledList_72H),1)],axis=0) for j in np.arange(0,12,1)]
    MONLIST_1M = [pd.concat([ScaledList_1M[u][j] for u in np.arange(0,len(ScaledList_1M),1)],axis=0) for j in np.arange(0,12,1)]
    VAR_1H = [np.nanvar(MONLIST_HR[i]) for i in np.arange(0,12,1)]
    SKEW_1H = [skew(MONLIST_HR[i]) for i in range(0, 12)]
    PROB_1H = [len(MONLIST_HR[i].values[MONLIST_HR[i].values<wet_threshold])/len(MONLIST_HR[i].values) for i in np.arange(0,12,1)]
    VAR_72H = [np.nanvar(MONLIST_72H[i]) for i in np.arange(0,12,1)]
    VAR_1M = [np.nanvar(MONLIST_1M[i]) for i in np.arange(0,12,1)]
    DailyScaledDF = pd.DataFrame(pd.concat(MONLIST,axis=0))
    DailyScaledDF['Year'] = [DailyScaledDF.index[0].year for i in np.arange(0,len(DailyScaledDF),1)]

    H1ScaledDF = pd.DataFrame(pd.concat(MONLIST_HR,axis=0))
    H1ScaledDF['Year'] = [H1ScaledDF.index[0].year for i in np.arange(0,len(H1ScaledDF),1)]

    H72ScaledDF = pd.DataFrame(pd.concat(MONLIST_72H,axis=0))
    H72ScaledDF['Year'] = [H72ScaledDF.index[0].year for i in np.arange(0,len(H72ScaledDF),1)]

    H1MScaledDF = pd.DataFrame(pd.concat(MONLIST_1M,axis=0))
    H1MScaledDF['Year'] = [H1MScaledDF.index[0].year for i in np.arange(0,len(H1MScaledDF),1)]

    STAN_VAR_1H =  np.mean([np.nanvar(H1ScaledDF['value'][H1ScaledDF['Year']==i]) for i in np.unique(H1ScaledDF['Year'])])
    STAN_SKEW_1H = np.mean([skew(H1ScaledDF['value'][H1ScaledDF['Year']==i], nan_policy='omit') for i in np.unique(H1ScaledDF['Year'])])
    STAN_MEAN_24H = np.mean([np.nanmean(DailyScaledDF['value'][DailyScaledDF['Year']==i]) for i in np.unique(DailyScaledDF['Year'])])
    STAN_VAR_24H = np.mean([np.nanvar(DailyScaledDF['value'][DailyScaledDF['Year']==i]) for i in np.unique(DailyScaledDF['Year'])])
    STAN_SKEW_24H = np.mean([skew(DailyScaledDF['value'][DailyScaledDF['Year']==i]) for i in np.unique(DailyScaledDF['Year'])])
    STAN_VAR_72H = np.mean([np.nanvar(H72ScaledDF['value'][H72ScaledDF['Year']==i]) for i in np.unique(H72ScaledDF['Year'])])
    STAN_VAR_1M = np.mean([np.nanvar(H1MScaledDF['value'][H1MScaledDF['Year']==i]) for i in np.unique(H1MScaledDF['Year'])])

    STAT =  pd.DataFrame({'point_id':-1,'statistic_id':np.repeat(statistic_definitions2['statistic_id'],12),
    'name':np.repeat(statistic_definitions2['name'],12),
    'duration':np.repeat(statistic_definitions2['duration'],12),
    'month':np.tile(range(1,13),statistic_definitions2.shape[0]),
    'value':np.concatenate((VAR_1H,SKEW_1H,PROB_1H,MEAN_24H,VAR_24H,SKEW_24H,PROB_24H,ACF_24H,VAR_72H,VAR_1M)),
    'weight':np.repeat(statistic_definitions2['weight'],12),
    'gs':np.concatenate((np.repeat(STAN_VAR_1H,12),np.repeat(STAN_SKEW_1H,12),np.repeat(1,12),np.repeat(STAN_MEAN_24H,12),np.repeat(STAN_VAR_24H,12),
    np.repeat(STAN_SKEW_24H,12),np.repeat(1,24),np.repeat(STAN_VAR_72H,12),np.repeat(STAN_VAR_1M,12))),
    'phi':np.repeat(1,statistic_definitions2.shape[0]*12),'point_id2':pd.NA,'distance':pd.NA,'phi2':pd.NA})

    STAT.loc[STAT['name'].str.contains('autocorrelation'), 'lag'] = 1
    STAT.loc[STAT['name'].str.contains('probability_dry'), 'threshold'] = wet_threshold
    return STAT
    

def GetInterGaugeDistances(metadata):
    
    pairs = list(itertools.combinations(list(metadata['point_id']), 2))
    id1s,id2s,distances = [[] for i in range(3)]
    for id1, id2 in pairs:
        id1_x = metadata.loc[metadata['point_id'] == id1, 'easting'].values[0]
        id1_y = metadata.loc[metadata['point_id'] == id1, 'northing'].values[0]
        id2_x = metadata.loc[metadata['point_id'] == id2, 'easting'].values[0]
        id2_y = metadata.loc[metadata['point_id'] == id2, 'northing'].values[0]
        distance = ((id1_x - id2_x) ** 2 + (id1_y - id2_y) ** 2) ** 0.5
        id1s.append(id1)
        id2s.append(id2)
        distances.append(distance / 1000.0)  # m to km
    pair_metadata = pd.DataFrame({'point_id': id1s, 'point_id2': id2s, 'distance': distances})
    return pair_metadata



def GetCrossCorrel(DFLIST,IntergDF,MONTH,GAUGE_COUNT):
    '''
    DFLIST is ALLDF
    IntergDF = GetInterGaugeDistances(METADATA_FILEPATH)
    '''
    cor=[] 
    for i in np.arange(0,IntergDF.shape[0],1): 
        id1 = IntergDF['point_id'][i] 
        id2 = IntergDF['point_id2'][i]
        idx1 = id1 - 1
        idx2 = id2 - 1

        if idx1 >= len(DFLIST) or idx2 >= len(DFLIST):
            continue

        DIST = IntergDF['distance'][i]
        lag=0
        df1 = DFLIST[idx1]['1H']
        df2 = DFLIST[idx2]['1H']
        # 
        x = df1.loc[df1.index.month == MONTH]
        y = df2.loc[df2.index.month == MONTH]
        df3 = pd.merge(x, y, left_index=True, right_index=True)
        r, p = scipy.stats.pearsonr(df3['value_x'].iloc[lag:],df3['value_y'].shift(lag).iloc[lag:])
        MEAN_24H = np.nanmean(df1['value'][df1.index.month == MONTH]) / 3
        MEAN_24H_P2 = np.nanmean(df2['value'][df2.index.month == MONTH]) / 3
        cordf = pd.DataFrame([{'point_id':id1,'statistic_id':9, 'name':'cross-correlation_lag0', 'duration':'1H', 'month':MONTH, 'value':r,'weight':6/GAUGE_COUNT, 'gs':1, 'phi':MEAN_24H, 'point_id2':id2, 'distance':DIST, 'phi2':MEAN_24H_P2}])
        cor.append(cordf)
    CORDF = pd.concat(cor,axis=0) 
    return CORDF


def exponential_model(distance, variance, length_scale, nugget=None):
    if nugget is None:
        _nugget = 1.0 - variance
    else:
        _nugget = nugget
    x = variance * np.exp(-distance / length_scale) + _nugget
    return x


def get_fitted_correlations(df, unique_months):
    bounds = ([0.01, 0.0], [1.0, 1e8])
    fitted_list = []
    param_list = []
    for month in unique_months:
        sub = df[df['month'] == month]
        parameters, _ = scipy.optimize.curve_fit(exponential_model,sub['distance'].values,sub['value'].values,bounds=bounds)
        Nugget, length_scale = parameters
        param_list.append({'month': month,'Nugget': Nugget,'length_scale': length_scale})
        fitted = exponential_model(sub['distance'].values, Nugget, length_scale)
        df_fit = pd.DataFrame({'distance': sub['distance'].values,'value': fitted,'month': month})
        fitted_list.append(df_fit)
    FITTED = pd.concat(fitted_list)
    PARAMS = pd.DataFrame(param_list)
    return FITTED, PARAMS


def GetPoolCrossCorrel(CROSSDF,GAUGE_COUNT):
    '''
    This function requires output of GetCrossCorrel(MONTH) as its input and two other functions should be formulated
    which are exponential_model and get_fitted_correlations
    ''' 
    nbins = min(CROSSDF.loc[(CROSSDF['month'] == 1)].shape[0], 20)
    distance_bins = np.linspace(CROSSDF['distance'].min() - 0.001,CROSSDF['distance'].max() + 0.001,nbins) # min and max ig distances
    bin_midpoints = (np.concatenate([np.array([0.0]), distance_bins[:-1]]) + distance_bins) / 2.0 # these are the midpoint distances
    CROSSDF['distance_bin']=np.digitize(CROSSDF['distance'], distance_bins)
    cc2 = CROSSDF.groupby(['month', 'distance_bin'])['value'].mean()
    cc2 = cc2.to_frame('value')
    cc2.reset_index(inplace=True)
    tmp = pd.DataFrame({'distance_bin': np.arange(bin_midpoints.shape[0], dtype=int), 'distance': bin_midpoints})
    cc2 = cc2.merge(tmp)
    cc2.sort_values(['distance_bin', 'month'], inplace=True)
    FITTED, PARAMS = get_fitted_correlations(cc2, list(range(1, 13)))
    FITTED.sort_values(['distance', 'month'], inplace=True)
    poolcross = pd.DataFrame({'point_id': -1,'statistic_id': 9,'name': 'cross-correlation_lag0','duration': '1H','month': FITTED['month'],'value': FITTED['value'],'weight': 6 / GAUGE_COUNT,
                              'gs': 1,'phi': 1, 'point_id2': -1, 'distance': FITTED['distance'],'phi2': 1})
    return poolcross



 

def GetCrossCorrel2(DFLIST,IntergDF,MONTH,GAUGE_COUNT):
    '''
    DFLIST is ALLDF
    IntergDF = GetInterGaugeDistances(METADATA_FILEPATH)
    '''
    cor=[] 
    for i in np.arange(0,IntergDF.shape[0],1): 
        id1 = IntergDF['point_id'][i] 
        id2 = IntergDF['point_id2'][i]
        idx1 = id1 - 1
        idx2 = id2 - 1

        if idx1 >= len(DFLIST) or idx2 >= len(DFLIST):
            continue

        DIST = IntergDF['distance'][i]
        lag=0
        df1 = DFLIST[idx1]
        df2 = DFLIST[idx2]
        x = df1.loc[df1['month'] == MONTH]
        y = df2.loc[df2['month'] == MONTH]
        df3 = pd.merge(x, y, left_index=True, right_index=True)
        r, p = scipy.stats.pearsonr(df3['rf_x'].iloc[lag:],df3['rf_y'].shift(lag).iloc[lag:])
        MEAN_24H = np.nanmean(df1['rf'][df1['month'] == MONTH]) / 3
        MEAN_24H_P2 = np.nanmean(df2['rf'][df2['month'] == MONTH]) / 3
        cordf = pd.DataFrame([{'point_id':id1,'statistic_id':9, 'name':'cross-correlation_lag0', 'duration':'1H', 'month':MONTH, 'value':r,'weight':6/GAUGE_COUNT, 'gs':1, 'phi':MEAN_24H, 'point_id2':id2, 'distance':DIST, 'phi2':MEAN_24H_P2}])
        cor.append(cordf)
    CORDF = pd.concat(cor,axis=0) 
    return CORDF


GMETA = pd.read_csv('/home/users/azhar199/DATA/NEWDATA/GRIDDED_WG_QC/METADATA_457.csv')
UKCPL = pd.read_csv('/home/users/azhar199/DATA/NEWDATA/SPATIAL_DS/LANDGRIDS_UKCP.csv')
UKCPL = UKCPL.rename(columns = {'easting':'easting_UKCP', 'northing':'northing_UKCP'})
SHP = '/home/users/azhar199/DATA/NEWDATA/GRIDDED_WG_QC/Shapefiles/WesternWales.shp'


SHP = gpd.read_file(SHP)
SHP = SHP.to_crs("EPSG:27700")

UKCPL_gdf = gpd.GeoDataFrame(UKCPL,geometry=gpd.points_from_xy(UKCPL['easting_UKCP'], UKCPL['northing_UKCP']),crs="EPSG:27700")
GMETA_gdf = gpd.GeoDataFrame(GMETA,geometry=gpd.points_from_xy(GMETA['easting'], GMETA['northing']),crs="EPSG:27700")
UKCPL_in = gpd.sjoin(UKCPL_gdf, SHP,how='inner', predicate='intersects').reset_index(drop=True)
GMETA_in = gpd.sjoin(GMETA_gdf,SHP,how='inner',predicate='intersects').reset_index(drop=True)


os.chdir('/home/users/azhar199/DATA/NEWDATA/GRIDDED_WG_QC/QCSTN')
GMETA_in['point_id'] = np.arange(1,len(GMETA_in['FILENAME'])+1,1)
FILENAME = GMETA_in['FILENAME']

# TSDF = []
# for i in FILENAME:
#     dfb = pd.read_parquet(i)
#     if dfb.shape[1]>=2:
#         dfb = dfb.iloc[:, 0:2] 
        
#     dfb.columns=['datetime','value']
#     dfb['datetime'] = pd.to_datetime(dfb['datetime'],format='%Y-%m-%d %H:%M:%S') 
#     dfb = dfb[dfb['datetime'].dt.year.isin(np.arange(2001,2021,1))].reset_index(drop=True)
#     dfb.index = dfb['datetime']
#     TSDF.append(dfb)

# SD = {12: 1, 1: 1, 2: 1,  3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}   
# ALLDF = [prepare_point_timeseries(df,season_definitions = SD,completeness_threshold = 0,durations = ['1H','24H','72H','1M'],outlier_method = 'trim',
#                                   maximum_relative_difference = 2, maximum_alterations = 5) for df in TSDF]

# REF = pd.concat([GetMonthStats(ALLDF[i],i,0.1,len(FILENAME)) for i in np.arange(0,len(ALLDF),1)],axis=0)
# FINAL = pd.concat([REF,GetPooledMonthStats(ALLDF,0.1,len(FILENAME))],axis=0)
# IGD = GetInterGaugeDistances(GMETA_in)
# CROSSCOR = pd.concat([GetCrossCorrel(ALLDF,IGD,i,len(FILENAME)) for i in np.arange(1,13,1)],axis=0)
# POOLCROSS = GetPoolCrossCorrel(CROSSCOR,len(FILENAME))
# reference_statistics = pd.concat([FINAL,POOLCROSS],axis=0)
# reference_statistics.loc[reference_statistics['name'] == 'cross-correlation_lag0','lag'] = 0
# Gaugepar = get_fitted_correlations(CROSSCOR,np.arange(1,13,1))

MEMS = ['/badc/ukcp18/data/land-cpm/uk/5km/rcp85/01/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/04/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/05/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/06/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/07/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/08/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/09/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/10/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/11/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/12/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/13/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/15/pr/1hr/v20210615',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/23/pr/1hr/v20240423',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/25/pr/1hr/v20240423',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/27/pr/1hr/v20240423',
        '/badc/ukcp18/data/land-cpm/uk/5km/rcp85/29/pr/1hr/v20240423']

# def ExtractUKCPCorrelParams(MEMBER):
#     # DAT = sorted(glob.glob(f"{MEMS[MEMBER]}/*.nc"))[961:]
#     DAT = sorted(glob.glob(f"{MEMS[MEMBER]}/*.nc"))[721:961]
#     COORDS = UKCPL_in[['easting_UKCP','northing_UKCP']]
#     dsn = Dataset(DAT[0])
#     x_vals = dsn.variables['projection_x_coordinate'][:]  
#     y_vals = dsn.variables['projection_y_coordinate'][:]  
#     x_dict = {val: idx for idx, val in enumerate(x_vals)}
#     y_dict = {val: idx for idx, val in enumerate(y_vals)}
#     COORDS['x_index'] = COORDS['easting_UKCP'].map(x_dict)
#     COORDS['y_index'] = COORDS['northing_UKCP'].map(y_dict)
    
#     UKCPL_in['point_id'] = np.arange(1,UKCPL_in.shape[0]+1,1)
    
#     def Get_UKCP_RF(FILES):
#         dsn = Dataset(FILES)
#         time = dsn.variables['time'][:]
#         time_units = dsn.variables['time'].units
#         time_cal = dsn.variables['time'].calendar
#         dates = num2date(time, units=time_units, calendar=time_cal)
#         pcpl = []
#         for i in np.arange(0,COORDS.shape[0],1):
#             precip = pd.DataFrame({'rf':dsn.variables['pr'][0,:,COORDS['y_index'][i],COORDS['x_index'][i]]})
#             precip['year'] = [u.year for u in dates]
#             precip['month'] = [u.month for u in dates]
#             pcpl.append(precip)
#         return pcpl
    
#     UKCP_RF = [Get_UKCP_RF(FILES) for FILES in DAT]
#     LINE_RFL = [pd.concat([UKCP_RF[i][j] for i in np.arange(0,len(UKCP_RF),1)],axis=0).reset_index(drop=True) for j in np.arange(0,len(UKCP_RF[0]),1)]
    
#     for i in np.arange(0,len(LINE_RFL),1):
#         LINE_RFL[i].loc[LINE_RFL[i]['rf'] < 0.1, 'rf'] = 0
    
    
#     UKCPL_in2 = UKCPL_in.rename(columns={'easting_UKCP':'easting','northing_UKCP':'northing'})	
#     IGD_UKCP = GetInterGaugeDistances(UKCPL_in2)
#     CROSS_CORREL_UKCP = pd.concat([GetCrossCorrel2(LINE_RFL,IGD_UKCP,u,len(FILENAME)) for u in np.arange(1,13,1)],axis=0)
#     param0,param1 = get_fitted_correlations(CROSS_CORREL_UKCP,np.arange(1,13,1))
#     param1['Member'] = 'M' + re.search(r'rcp85/(\d{2})/', MEMS[MEMBER]).group(1)
#     # CROSS_CORREL_UKCP['Member'] = 'M' + re.search(r'rcp85/(\d{2})/', MEMS[MEMBER]).group(1)
#     # return CROSS_CORREL_UKCP
#     return param1
    
def ExtractUKCPCorrelParams(MEMBER):

    # DAT = sorted(glob.glob(f"{MEMS[MEMBER]}/*.nc"))[721:961]
    # DAT = sorted(glob.glob(f"{MEMS[MEMBER]}/*.nc"))[961:]
    DAT = sorted(glob.glob(f"{MEMS[MEMBER]}/*.nc"))[241:481]
    dsn = Dataset(DAT[0])
    x_vals = dsn.variables['projection_x_coordinate'][:]
    y_vals = dsn.variables['projection_y_coordinate'][:]
    x_lookup = {v: i for i, v in enumerate(x_vals)}
    y_lookup = {v: i for i, v in enumerate(y_vals)}
    coords = UKCPL_in[['easting_UKCP','northing_UKCP']].copy()
    coords["x_index"] = coords["easting_UKCP"].map(x_lookup).astype(int)
    coords["y_index"] = coords["northing_UKCP"].map(y_lookup).astype(int)
    x_index = coords["x_index"].to_numpy()
    y_index = coords["y_index"].to_numpy()
    ngrid = len(coords)

    rainfall = []
    years = []
    months = []

    for file in DAT:
        dsn = Dataset(file)
        t = dsn.variables["time"][:]
        dates = num2date(t,dsn.variables["time"].units,dsn.variables["time"].calendar)
        years.extend([d.year for d in dates])
        months.extend([d.month for d in dates])
        pr = dsn.variables["pr"][0]
        rf = np.empty((pr.shape[0], ngrid), dtype=np.float32)

        for k, (yy, xx) in enumerate(zip(y_index, x_index)):
            rf[:, k] = pr[:, yy, xx]

        rainfall.append(rf)

    rainfall = np.vstack(rainfall)
    rainfall[rainfall < 0.1] = 0
    years = np.asarray(years)
    months = np.asarray(months)

    # ---------------------------------------------------------
    # Gauge metadata
    # ---------------------------------------------------------

    meta = UKCPL_in.rename(columns={"easting_UKCP":"easting","northing_UKCP":"northing"}).copy()
    meta["point_id"] = np.arange(1, len(meta)+1)
    igd = GetInterGaugeDistances(meta)
    i = igd["point_id"].to_numpy()-1
    j = igd["point_id2"].to_numpy()-1
    dist = igd["distance"].to_numpy()

    # ---------------------------------------------------------
    # Monthly correlations
    # ---------------------------------------------------------

    out = []

    for month in range(1,13):

        mask = months == month
        X = rainfall[mask]
        means = np.nanmean(X, axis=0)/3
        C = np.corrcoef(X, rowvar=False)
        corr = C[i, j]
        out.append(pd.DataFrame({"point_id": i+1,"point_id2": j+1, "distance": dist, "month": month, "value": corr,"phi": means[i],"phi2": means[j],"statistic_id":9,"name":"cross-correlation_lag0","duration":"1H", "weight":6/len(FILENAME),"gs":1}))

    CROSS_CORREL_UKCP = pd.concat(out, ignore_index=True)
    _, param1 = get_fitted_correlations(CROSS_CORREL_UKCP,np.arange(1,13))
    param1["Member"] = ("M"+re.search(r"rcp85/(\d{2})/",MEMS[MEMBER]).group(1))
    return param1

if __name__ == "__main__":

    MEMBER = int(sys.argv[1])
    MNU = ['01', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '15', '23', '25', '27', '29']
    outdir = "/home/users/azhar199/DATA/NEWDATA/GRIDDED_WG_QC/CORRELATION/PARAMS_ALL/WesternWales"
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"PARAMS_UKCP_M{MNU[MEMBER]}_WesternWales_SingleExpo_2001_2020.csv") 
    df = ExtractUKCPCorrelParams(MEMBER)
    df.to_csv(outpath, index=False)

