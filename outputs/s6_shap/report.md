# s6 SHAP

Global importance (top 15, final model):

|                 |   mean |SHAP| |
|:----------------|--------------:|
| FORMATION_CAT   |        0.7358 |
| GROUP_CAT       |        0.4845 |
| GR              |        0.3824 |
| GR_RMEAN9       |        0.2852 |
| DTC             |        0.2395 |
| Z_LOC           |        0.2176 |
| RHOB            |        0.2015 |
| RHOB_RMEAN9     |        0.1577 |
| LOG_RDEP_RMEAN9 |        0.1521 |
| DTC_RMEAN9      |        0.1492 |
| NPHI            |        0.1463 |
| DEPTH_MD        |        0.1393 |
| SP              |        0.1096 |
| DTC_RSTD9       |        0.1071 |
| RHOB_RSTD9      |        0.1065 |

Halite in well 17/4-1 (400 true-halite samples):

**baseline**: mean P(halite) 0.01, mean P(shale) 0.88
- pushes towards shale: {'FORMATION_CAT': -0.574, 'Y_LOC': -0.54, 'MUDWEIGHT': -0.33, 'X_LOC': -0.118, 'RHOB_DIFF': -0.093, 'PEF_RSTD9': -0.066}
- pushes towards halite: {'GROUP_CAT': 2.884, 'GR': 2.321, 'GR_RMEAN9': 2.249, 'LOG_RDEP': 0.867, 'DTC_RMEAN9': 0.774, 'LOG_RDEP_RMEAN9': 0.482}

**final**: mean P(halite) 0.92, mean P(shale) 0.03
- pushes towards shale: {'FORMATION_CAT': -0.309, 'PEF_RMEAN9': -0.089, 'LOG_RDEP_RSTD9': -0.072, 'LOG_RDEP_DIFF': -0.069, 'DRHO': -0.069, 'PEF_RSTD9': -0.063}
- pushes towards halite: {'GROUP_CAT': 4.522, 'GR_RMEAN9': 3.948, 'LOG_RDEP_RMEAN9': 3.303, 'GR': 2.815, 'LOG_RDEP': 1.104, 'DTC': 0.939}

Plots: global_importance.png, beeswarm_*.png, halite_17_4-1_baseline.png, halite_17_4-1_final.png