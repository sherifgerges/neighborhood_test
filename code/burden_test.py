import numpy as np
from pygam import LogisticGAM, LinearGAM, s, f, te
import statsmodels.formula.api as smf
import statsmodels.api as sm

def get_ypred(df, vep_list):
    #df has locus, is_case, and vep columns for all vep in vep_list
    df = df[~np.any(df[vep_list].isna(), axis=1)].copy()
    locus_list = np.unique(df.locus)
    n_loci = len(locus_list)
    df['ypred'] = -1.0
    for i, l in enumerate(locus_list):
        if i%100 == 0:
            print(f'locus {i} out of {n_loci}')
        f = df.locus == l
        df2 = df[~f]

        ytrain = df2['is_case'].values
        
        aic = {}
        models = {}
        for vep in vep_list:
            xtrain = df2[[vep]].values
            models[vep] = LinearGAM(s(0), verbose=False, lam=1000).fit(xtrain, ytrain)
            aic[vep] = models[vep].statistics_['AIC']
        vep = max(aic, key=aic.get)
        model = models[vep]
        xpred = df.loc[f, vep].values.reshape(-1, 1)
        ypred = model.predict(xpred)
        df.loc[f, 'ypred'] = ypred
    return df
    
def burden_test(df, column, null_prob = 48496 / (48496 + 194644), filter=None):
    null_logit = np.log(null_prob / (1-null_prob))
    if column == 'logit_ypred_minus_offset':
        df['logit_ypred_minus_offset'] = np.log(df['ypred']/(1-df['ypred'])) - null_logit
    df['intercept'] = 1
    if filter is not None:
        data = df[filter]
    else:
        data = df
        
    model = smf.glm(
        f'is_case ~ {column} - 1',
        data=data,
        offset=null_logit*data.intercept,
        family=sm.families.Binomial(),
    ).fit(disp=False)
    return model.pvalues[0]