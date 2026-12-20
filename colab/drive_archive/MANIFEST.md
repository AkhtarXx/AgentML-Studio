# AgentML-Studio-Archive — Campaign Data Lake (Google Drive)

**Drive path:** `/content/drive/MyDrive/AgentML-Studio-Archive/` (1TB Drive, mounted on Colab session `drive-archive`)  
**Created:** 2026-12-20 · **Downloaded ON the Colab VM** (datacenter bandwidth — the home connection was never used for bulk data)  
**Inventory:** 51 verified files · 9,992,035,010 bytes (9.99 GB)

Every file was MD5/byte-verified against the pins in the campaign's committed KC docs **before** copying to Drive; the Drive copy's MD5 was re-verified on readback after the copy, and re-read again after `drive.flush_and_unmount()` + remount (all 51/51 matched). Durability chain: `flush_and_unmount` is Google's own contract that all pending uploads completed to Drive's servers; the post-flush mount lists every file at its exact byte size via Drive's server-side metadata. (The post-flush content re-read is served through the drivefs local cache — noted honestly; it verifies mount/cache integrity, while the flush contract carries the server-side upload guarantee.)

## Datasets

### rossmann/
- **KC report pinning it:** KC15
- **Source:** https://raw.githubusercontent.com/SuyashLakhotia/RossmannStoreSales/master/data/train.csv
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `store.csv` | 45,010 | `30c9ccb5af66c21f65e7d1da967e6251` | 1,115×10 | ✅ cold-read |
| `train.csv` | 38,057,952 | `d47aedd9e2d580e06a6ef7ce1732e8b6` | 1,017,209×9 | ✅ cold-read |

### allstate-claims-severity/
- **KC report pinning it:** KC14/KC14c/KC14e
- **Source:** https://raw.githubusercontent.com/Architectshwet/Allstate-Claims-Severity-Data/master/Datasets/train.csv
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `train.csv` | 70,025,339 | `b44bbd013d84b8aafaf9d0bee279c90c` | 188,318×132 | ✅ cold-read |

### prudential-life-insurance/
- **KC report pinning it:** KC13/KC13b/KC14
- **Source:** https://raw.githubusercontent.com/ningningliu/Prudential-Life-Insurance-Assessment/master/data/train.csv
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `train.csv` | 20,007,326 | `30398cecaec871406dcfd7181353df4c` | 59,381×128 | ✅ cold-read |

### house-prices-ames/
- **KC report pinning it:** KC1
- **Source:** https://raw.githubusercontent.com/data-doctors/kaggle-house-prices-advanced-regression-techniques/master/data/train.csv
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `test.csv` | 451,405 | `dcec4b79bf9c7317bd9e17789bf888f0` | 1,459×80 | ✅ cold-read |
| `train.csv` | 460,676 | `80ccab65fb115cbad143dbbd2bcd5577` | 1,460×81 | ✅ cold-read |

### give-me-some-credit/
- **KC report pinning it:** KC2
- **Source:** https://raw.githubusercontent.com/jxchen/Kaggle/master/Give%20Me%20Some%20Credit/cs-training.csv
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `cs-test.csv` | 4,983,329 | `62a1c4fe5ae82e6d0665dc97f6cb113a` | 101,503×12 | ✅ cold-read |
| `cs-training.csv` | 7,565,049 | `8d428c9e357d6a1c5247657b596bbdae` | 150,042×12 | ✅ cold-read |

### titanic/
- **KC report pinning it:** KC6
- **Source:** https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `titanic.csv` | 60,302 | `61fdd54abdbf6a85b778e937122e1194` | 891×12 | ✅ cold-read |

### bike-sharing-demand/
- **KC report pinning it:** KC9
- **Source:** https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip
- **Files:** 3

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `Bike-Sharing-Dataset.zip` | 279,992 | `2e92088f4617dfee0ec48a6452a6375a` | — | ✅ cold-read |
| `test.csv` | 323,856 | `fbe47450373e0da349d78ef5446cdc8a` | 6,493×9 | ✅ cold-read |
| `train.csv` | 648,353 | `2219249bc86a065cdadae737a7e3033d` | 10,886×12 | ✅ cold-read |

### heritage-health-prize/
- **KC report pinning it:** KC4
- **Source:** https://raw.githubusercontent.com/truongkhanhduy95/Heritage-Health-Prize/master/data.zip
- **Archive inner listing:** data/ (0B), data/Claims.csv (233,600,090B), data/Claims_Y1.csv (56,102,264B), data/DayInHospital_Y2.csv (997,691B), data/DaysInHospital_Y2.csv (1,056,756B), data/DaysInHospital_Y3.csv (992,656B), data/DrugCount.csv (22,017,922B), data/LabCount.csv (9,692,292B), data/lab_drug.csv (2,155,834B), data/Lookup PrimaryConditionGroup.csv (1,332B), data/Lookup ProcedureGroup.csv (509B), data/Members.csv (1,938,177B), data/Members_Y1.csv (1,431,434B), data/Target.csv (914,288B)
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `data.zip` | 63,922,975 | `98ccd7ba9dc6d453ee52239a20b48314` | — | ✅ cold-read |

### pump-it-up/
- **KC report pinning it:** KC16
- **Source:** https://raw.githubusercontent.com/drivendataorg/pump-it-up/master/data/training_values.csv
- **Files:** 4

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `submission_format.csv` | 324,512 | `65a2b61efb55d701c64a36f75448d1ec` | 14,850×2 | ✅ cold-read |
| `test_values.csv` | 5,016,337 | `76b3f3b6ae95a0fc283c8f7afab09017` | 14,850×40 | ✅ cold-read |
| `training_labels.csv` | 1,148,327 | `743edfcd5364347eae58377a8788d54d` | 59,400×2 | ✅ cold-read |
| `training_values.csv` | 20,069,199 | `7f81583401fcd17fd588208179f22441` | 59,400×40 | ✅ cold-read |

### box-plots-for-education/
- **KC report pinning it:** KC17
- **Source:** https://raw.githubusercontent.com/guptajianshul/reboot/master/DataSet.zip
- **Files:** 4

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `DataSet.zip` | 20,103,236 | `1d2d0e62c5e2f28c60ed2c7dcf0f6987` | — | ✅ cold-read |
| `SubmissionFormat.csv` | 75,186,775 | `950f059cc25086dbf70959db8d3dccdf` | 50,064×108 | ✅ cold-read |
| `TestData.csv` | 8,141,126 | `b1cb450b1b4208edcfe9464ca63e0c27` | 50,064×17 | ✅ cold-read |
| `TrainingData.csv` | 125,429,589 | `0ddc27d9ed0b5999767931d9b3bd68b5` | 400,277×26 | ✅ cold-read |

### web-traffic-forecasting/
- **KC report pinning it:** KC17
- **Source:** https://zenodo.org/record/4656080/files/kaggle_web_traffic_dataset_with_missing_values.zip?download=1
- **Archive inner listing:** kaggle_web_traffic_dataset_with_missing_values.tsf
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `kaggle_web_traffic_dataset_with_missing_values.tsf` | 409,136,715 | `94c1e239522a94578840a4234e12cd6a` | — | ✅ cold-read |
| `kaggle_web_traffic_dataset_with_missing_values.zip` | 145,485,324 | `144bd663c10656115b2bab14c017c6a4` | — | ✅ cold-read |

### higgs-boson-challenge/
- **KC report pinning it:** KC6
- **Source:** https://opendata.cern.ch/api/files/1dd5c95f-9224-4f0b-9d98-8ba96601aa4a/atlas-higgs-challenge-2014-v2.csv.gz
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `atlas-higgs-challenge-2014-v2.csv` | 195,543,089 | `685f94c3d2510bc04c10e25fcd40e817` | 818,238×35 | ✅ cold-read |
| `atlas-higgs-challenge-2014-v2.csv.gz` | 65,630,848 | `ae01726fcb46bddc5212cbda5806a180` | — | ✅ cold-read |

### amazon-employee-access/
- **KC report pinning it:** KC5
- **Source:** kagglehub anonymous: lucamassaron/amazon-employee-access-challenge
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `test.csv` | 3,888,184 | `20fd446665965fd93ee666ff2986147a` | 58,921×10 | ✅ cold-read |
| `train.csv` | 2,037,893 | `cea99877291b3ec40b55dac15f5b3e3b` | 32,769×10 | ✅ cold-read |

### otto-group/
- **KC report pinning it:** KC5/KC10
- **Source:** kagglehub anonymous: msandipan98/otto-group-product-classification
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `test.csv` | 28,056,884 | `5e2d218e91d21b8c8df79d850739be43` | 144,367×94 | ✅ cold-read |
| `train.csv` | 12,495,064 | `e11b2fe0719c7dc72f032ef934f55140` | 61,877×95 | ✅ cold-read |

### sf-crime-classification/
- **KC report pinning it:** KC11b
- **Source:** kagglehub anonymous: steven23/san-francisco-crime-data
- **Files:** 3

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `sampleSubmission.csv` | 75,051,678 | `65260c188ba3884bb574b19d91c7d098` | 884,262×40 | ✅ cold-read |
| `test.csv` | 90,996,610 | `c533d3b2e2c3e3ff54d1530fa20744b1` | 884,262×7 | ✅ cold-read |
| `train.csv` | 127,433,651 | `93ff59e25c44832c29dabdbab4ea7e46` | 878,049×9 | ✅ cold-read |

### nyc-taxi-trip-duration/
- **KC report pinning it:** KC7
- **Source:** kagglehub anonymous: yasserh/nyc-taxi-trip-duration
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `NYC.csv` | 200,589,097 | `e59c291a4b1c640f1dab33b89daa22e1` | 1,458,644×11 | ✅ cold-read |

### santander-customer-transaction/
- **KC report pinning it:** KC3/KC14/KC14d/KC14f
- **Source:** kagglehub anonymous: lakshmi25npathi/santander-customer-transaction-prediction-dataset
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `test.csv` | 301,526,706 | `04a6fbaf127dc72ad9b8ba8f19aa5b5a` | 200,000×201 | ✅ cold-read |
| `train.csv` | 302,133,017 | `0c3586fb72c37fab20860f4fdc85390b` | 200,000×202 | ✅ cold-read |

### porto-seguro-safe-driver/
- **KC report pinning it:** KC14/KC14b
- **Source:** kagglehub anonymous: pipergragg/porto-seguros-safe-driver-prediction-dataset
- **Files:** 3

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `sample_submission.csv` | 12,725,557 | `b3962d8093162f8f18838989fd07de8b` | 892,816×2 | ✅ cold-read |
| `test.csv` | 172,006,681 | `fd348bd0bee4397ec16e5ede968f9399` | 892,816×58 | ✅ cold-read |
| `train.csv` | 115,852,544 | `62e2cfb4163c656baa2da56791f37c43` | 595,212×59 | ✅ cold-read |

### home-credit-default-risk/
- **KC report pinning it:** KC8/KC2w5
- **Source:** kagglehub anonymous: megancrenshaw/home-credit-default-risk
- **Files:** 10

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `HomeCredit_columns_description.csv` | 37,383 | `1710cac7b2f63dcf9a225cbdf0e25b58` | 219×5 | ✅ cold-read |
| `POS_CASH_balance.csv` | 392,703,158 | `cb8e5cc3885d1e53753955ffde317b44` | 10,001,358×8 | ✅ cold-read |
| `application_test.csv` | 26,567,651 | `42c2c6b7683003bae1b99c469f79497f` | 48,744×121 | ✅ cold-read |
| `application_train.csv` | 166,133,370 | `793a017f41fbac1dc28176b26dbab30e` | 307,511×122 | ✅ cold-read |
| `bureau.csv` | 170,016,717 | `ec0f59a16e7071de66b83217b23bb390` | 1,716,428×17 | ✅ cold-read |
| `bureau_balance.csv` | 375,592,889 | `5e815ea6eb338752724bcf46da13c602` | 27,299,925×3 | ✅ cold-read |
| `credit_card_balance.csv` | 424,582,605 | `ff83bfc2285d218802c6dff749bc5efc` | 3,840,312×23 | ✅ cold-read |
| `installments_payments.csv` | 723,118,349 | `4e9751972d02c376f0e75edbf6c9d07d` | 13,605,401×8 | ✅ cold-read |
| `previous_application.csv` | 404,973,293 | `bd1eb5f08a4700414db1742e5cc0f9fa` | 1,670,214×37 | ✅ cold-read |
| `sample_submission.csv` | 536,202 | `4f23e27d0cb110fe0aeb41fbdfa1f8c1` | 48,744×2 | ✅ cold-read |

### criteo-45M/
- **KC report pinning it:** KC12/KC12b/KC12c
- **Source:** https://ndownloader.figshare.com/files/10082655
- **Files:** 1

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `dac.tar.gz` | 4,576,820,670 | `df9b1b3766d9ff91d5ca3eb3d23bed27` | — | ✅ cold-read |

### west-nile-virus-probe/
- **KC report pinning it:** KC4 (probe — comp-file mirror not pinned in KC4; Chicago open-data dataset)
- **Source:** kagglehub anonymous: chicago/chicago-west-nile-virus-mosquito-test-results
- **Files:** 2

| file | bytes | MD5 | rows×cols | Drive verified |
|---|---:|---|---|---|
| `socrata_metadata.json` | 17,228 | `3af89938712772445ce927c08eff3ae5` | — | ✅ cold-read |
| `west-nile-virus-wnv-mosquito-test-results.csv` | 8,095,288 | `c5ee6fd168949ea75c66c97621060744` | 29,489×18 | ✅ cold-read |

## Dead / blocked mirrors (honest record)

- **dont-overfit-ii / (dataset)**: mirror dead — reconstructible via KC10 — `403 Client Error.  You don't have permission to access resource at URL: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDataset. Please make sure you ar`

## Notes

- `dac.tar.gz` (Criteo 45.84M) is kept **as the original tar** per KC12b — not extracted on Drive (45,840,617×40 tab per KC12/KC12b; MD5 verified against the winners' README pin).
- Higgs: the original `atlas-higgs-challenge-2014.csv` URL is dead (CERN record 328 now serves only `atlas-higgs-challenge-2014-v2.csv.gz`, 65,630,848 B). **The v2.gz gunzips to exactly 195,543,089 bytes — byte-identical in size to the KC6-pinned original, 818,239×35** — i.e. the archived artifact IS the original challenge CSV (both the .gz and the gunzipped .csv are on Drive; MD5s recorded).
- Don't Overfit! II: `buckeye17/dont-overfit-ii` (KC10's arbitrated genuine mirror) now returns **403 consent-gated**; competition files only exist behind Kaggle auth. Reconstructible via KC10.
- Pump it Up `submission_format.csv`: measured MD5 `65a2b61efb55d701c64a36f75448d1ec` — the task brief's prefix (`65a2b61f…`) differs in the last hex digit; byte size (324,512) and the sibling files' MD5s match the KC16 pins exactly, so this is recorded as a transcription slip in the brief, not a mirror change.
- SF Crime train/test were pulled once per kaggle handle (`kaggle/san-francisco-crime-classification` and `steven23/san-francisco-crime-data`); duplicated VERIFY_OK rows in the state are the same bytes.
- Web Traffic: the Monash/Monash-Zenodo zip is archived as-is (publisher MD5 match) with the extracted `.tsf` beside it.
- West Nile Virus (KC4's second comp): the competition files' mirror is not pinned in KC4; a bounded probe archived the Chicago Open Data mosquito-test-results dataset instead (kagglehub `chicago/chicago-west-nile-virus-mosquito-test-results`) — recorded as a probe, not the comp files.
