# Data

`Data_France_Load_2016_2025.csv`: hourly data for France, 1 October 2016 – 30 September 2025, from the
ENTSO-E Transparency Platform (https://transparency.entsoe.eu): day-ahead price, actual total load and
actual generation per production type. Separator `;`, decimal point `.`.

| Column | Content | Unit |
|---|---|---|
| `date` | start of the hour, `dd/mm/yyyy hh:mm`, UTC | — |
| `fr_price` | day-ahead price, France | EUR/MWh |
| `fr_load` | actual total load | MW |
| `fr_<type>` | actual generation per production type (biomass, fossil gas, fossil hard coal, fossil oil, hydro pumped storage, hydro run-of-river and pondage, hydro water reservoir, nuclear, solar, waste, wind onshore, wind offshore, energy storage) | MW |
| `fr_import`, `fr_export` | cross-border physical flows | MW |

Only `date`, `fr_price`, `fr_load` and the generation of run-of-river hydro, solar, wind, biomass and waste
are used: the residual demand is X = load − (run-of-river + solar + wind onshore + wind offshore + biomass
+ waste). Empty cells are missing values.
