# PakAddress output schema and scoring rubric

Frozen on 2026-11-28 before any model was trained or any test output was seen.

## Output

The model returns one JSON object with exactly these 8 keys in this order. A missing value is `null`.

| Key | Meaning | Examples |
| --- | --- | --- |
| `house` | House, plot, flat, shop or apartment number with its English type word | `House 234-A`, `Flat 148`, `Shop 12`, `Plot 838` |
| `street` | Numbered street/lane/road, or a named road | `Street 14-A`, `Lane 3`, `Rashid Road`, `Airport Road` |
| `area` | Locality inside the settlement: colony, sector, block, phase, mohalla, town, housing society | `Gulshan-e-Iqbal Block 10-A`, `DHA Phase 2`, `F-6/4`, `Prime Minister Colony` |
| `city` | The most specific settlement named: city, town, village, chak or goth. If only a tehsil is named, the tehsil's town | `Lalamusa`, `Wah Cantt`, `Shukhdara`, `Chak 123 GB` |
| `tehsil` | Tehsil or taluka, only when the text states one | `Phalia`, `Kharian`, `Hala` |
| `district` | District stated in the text, otherwise the district the city is in when known. Karachi: the Karachi district when the area identifies it, else `null` | `Mandi Bahauddin`, `Karachi East` |
| `province` | One of `Punjab`, `Sindh`, `Khyber Pakhtunkhwa`, `Balochistan`, `Islamabad Capital Territory`, `Gilgit-Baltistan`, `Azad Kashmir`. `null` outside Pakistan | `Punjab` |
| `landmark` | Reference point: near/opposite/behind something, post office, school, chowk, hospital | `Near Emco Factory`, `Post Office Ellah Abad` |

Spelling: common Pakistani English spelling of place names (`Dera Ismail Khan`, `Mandi Bahauddin`, `Rahim Yar Khan`). Roman Urdu type words become English (`makan`/`ghar` → House, `gali` → Street, `sarak` → Road, `dukan` → Shop).

## Scoring

Write once, apply to every system (base model, rule parser, fine-tuned model, quantized model).

1. **Valid JSON**: the reply parses as a JSON object (a single fenced block is unwrapped first). Missing keys count as `null`; extra keys are ignored.
2. **Normalization before comparing**: lowercase; remove `no`, `number`, `#`; keep only letters and digits. `Gulshan e Iqbal` = `Gulshan-e-Iqbal`, `234a` = `234-A`.
3. **Aliases**: gold and predicted city/district/province are both mapped through the same public alias table (`data/manual_towns.tsv`, district fixes, province short names such as `KPK`, `AJK`, `GB`, `ICT`). So `D.I. Khan` = `Dera Ismail Khan` for every system.
4. **Alternatives**: a gold value may list accepted alternatives separated by `|` (for example a town in a district created after 2021: `Gujranwala|Wazirabad`).
5. **Field accuracy**: per field, prediction equals gold after normalization (`null` must match `null`).
6. **Headline metrics**
   - `admin_exact`: city, tehsil, district and province all correct. This is what a courier needs to route a parcel.
   - `all_exact`: all 8 fields correct.
   - `city_acc`, `district_acc`, `province_acc`: single-field accuracy.
   - `area_f1`, `landmark_f1`: token F1 for the free-text fields, averaged over examples where gold or prediction is non-null.
7. Generation: temperature 0, same system prompt, same max tokens (160) for every model.

## Test sets

| Set | Source | Size | Use |
| --- | --- | --- | --- |
| `test_real` | Real customer-typed address strings from the public Gufhtugu Publications orders dataset (Kaggle), hand-labeled | ~300 | Final proof only, never trained on or tuned on |
| `dev_real` | Disjoint real strings from the same dataset, hand-labeled | ~100 | Model/checkpoint selection |
| `test_synth` | Generator output with held-out templates and noise seeds | 500 | Scale check |

No string in the test sets appears in training data (checked after normalization).
