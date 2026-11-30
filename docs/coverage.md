# Coverage

## Countries

The pipeline produces emissions factors for the following countries and territories, identified by ISO 3166-1 alpha-3 code.

### Territorial extent

A country's footprint is its **full national boundary** (World Bank admin-0) intersected with the ten-degree tiles the source datasets actually publish. A country appears below when it touches at least one published tile *and* carries crop production for the pipeline to attribute emissions to.

The first half is a property of the source data rather than a curated list, so the set can shift when an upstream dataset is refreshed. The second half is a list: eight countries touch a published tile but grow nothing the pipeline can produce a factor for — Saint Barthélemy, Gibraltar, Greenland, Saint Martin, Monaco, Nauru, Tuvalu and the Holy See — and no property of the geometry separates them, so they are named explicitly as `worldbank_jurisdictions.UNPRODUCTIVE_ISO_3166S` and excluded there — by `get_all_iso_3166s`, which is what `--backfill` runs, and by `tools/build-tiled-countries.py`, which reads the same constant. The table below and `validation/data/tiled_iso_3166s.json` are the same 221 codes; regenerating that file is what keeps them so.

Taiwan is its own country, `TWN`, following CEDA's convention. The World Bank layers record it inconsistently: admin 1 gives Taiwan a unit of its own, `TWN001`, but files it under China, and admin 0 has no Taiwan at all. The ingest separates the two (`worldbank_jurisdictions.with_taiwan_carved_out_of_china` and `with_taiwan_province_separated`). `TWN` covers the main island and Penghu; Kinmen and Matsu stay with China.

| Country                               | ISO 3166-1 alpha-3 |
| ------------------------------------- | ------------------ |
| Afghanistan                           | AFG                |
| Åland Islands                         | ALA                |
| Albania                               | ALB                |
| Algeria                               | DZA                |
| American Samoa                        | ASM                |
| Andorra                               | AND                |
| Angola                                | AGO                |
| Anguilla                              | AIA                |
| Antigua and Barbuda                   | ATG                |
| Argentina                             | ARG                |
| Armenia                               | ARM                |
| Aruba                                 | ABW                |
| Australia                             | AUS                |
| Austria                               | AUT                |
| Azerbaijan                            | AZE                |
| Bahamas                               | BHS                |
| Bahrain                               | BHR                |
| Bangladesh                            | BGD                |
| Barbados                              | BRB                |
| Belarus                               | BLR                |
| Belgium                               | BEL                |
| Belize                                | BLZ                |
| Benin                                 | BEN                |
| Bermuda                               | BMU                |
| Bhutan                                | BTN                |
| Bolivia                               | BOL                |
| Bonaire, Sint Eustatius and Saba      | BES                |
| Bosnia and Herzegovina                | BIH                |
| Botswana                              | BWA                |
| Brazil                                | BRA                |
| Brunei Darussalam                     | BRN                |
| Bulgaria                              | BGR                |
| Burkina Faso                          | BFA                |
| Burundi                               | BDI                |
| Cambodia                              | KHM                |
| Cameroon                              | CMR                |
| Canada                                | CAN                |
| Cayman Islands                        | CYM                |
| Central African Republic              | CAF                |
| Chad                                  | TCD                |
| Chile                                 | CHL                |
| China                                 | CHN                |
| Colombia                              | COL                |
| Comoros                               | COM                |
| Congo                                 | COG                |
| Congo, The Democratic Republic of the | COD                |
| Costa Rica                            | CRI                |
| Côte d'Ivoire                         | CIV                |
| Croatia                               | HRV                |
| Cuba                                  | CUB                |
| Curaçao                               | CUW                |
| Cyprus                                | CYP                |
| Czechia                               | CZE                |
| Denmark                               | DNK                |
| Djibouti                              | DJI                |
| Dominica                              | DMA                |
| Dominican Republic                    | DOM                |
| Ecuador                               | ECU                |
| Egypt                                 | EGY                |
| El Salvador                           | SLV                |
| Equatorial Guinea                     | GNQ                |
| Eritrea                               | ERI                |
| Estonia                               | EST                |
| Eswatini                              | SWZ                |
| Ethiopia                              | ETH                |
| Fiji                                  | FJI                |
| Finland                               | FIN                |
| France                                | FRA                |
| French Guiana                         | GUF                |
| French Southern Territories           | ATF                |
| Gabon                                 | GAB                |
| Gambia                                | GMB                |
| Georgia                               | GEO                |
| Germany                               | DEU                |
| Ghana                                 | GHA                |
| Greece                                | GRC                |
| Grenada                               | GRD                |
| Guadeloupe                            | GLP                |
| Guatemala                             | GTM                |
| Guernsey                              | GGY                |
| Guinea                                | GIN                |
| Guinea-Bissau                         | GNB                |
| Guyana                                | GUY                |
| Haiti                                 | HTI                |
| Honduras                              | HND                |
| Hong Kong                             | HKG                |
| Hungary                               | HUN                |
| Iceland                               | ISL                |
| India                                 | IND                |
| Indonesia                             | IDN                |
| Iran                                  | IRN                |
| Iraq                                  | IRQ                |
| Ireland                               | IRL                |
| Isle of Man                           | IMN                |
| Israel                                | ISR                |
| Italy                                 | ITA                |
| Jamaica                               | JAM                |
| Japan                                 | JPN                |
| Jersey                                | JEY                |
| Jordan                                | JOR                |
| Kazakhstan                            | KAZ                |
| Kenya                                 | KEN                |
| Kiribati                              | KIR                |
| Kosovo                                | XKX                |
| Kuwait                                | KWT                |
| Kyrgyzstan                            | KGZ                |
| Laos                                  | LAO                |
| Latvia                                | LVA                |
| Lebanon                               | LBN                |
| Lesotho                               | LSO                |
| Liberia                               | LBR                |
| Libya                                 | LBY                |
| Liechtenstein                         | LIE                |
| Lithuania                             | LTU                |
| Luxembourg                            | LUX                |
| Macao                                 | MAC                |
| Madagascar                            | MDG                |
| Malawi                                | MWI                |
| Malaysia                              | MYS                |
| Maldives                              | MDV                |
| Mali                                  | MLI                |
| Malta                                 | MLT                |
| Martinique                            | MTQ                |
| Mauritania                            | MRT                |
| Mauritius                             | MUS                |
| Mayotte                               | MYT                |
| Mexico                                | MEX                |
| Micronesia, Federated States of       | FSM                |
| Moldova                               | MDA                |
| Mongolia                              | MNG                |
| Montenegro                            | MNE                |
| Montserrat                            | MSR                |
| Morocco                               | MAR                |
| Mozambique                            | MOZ                |
| Myanmar                               | MMR                |
| Namibia                               | NAM                |
| Nepal                                 | NPL                |
| Netherlands                           | NLD                |
| New Caledonia                         | NCL                |
| New Zealand                           | NZL                |
| Nicaragua                             | NIC                |
| Niger                                 | NER                |
| Nigeria                               | NGA                |
| Norfolk Island                        | NFK                |
| North Korea                           | PRK                |
| North Macedonia                       | MKD                |
| Norway                                | NOR                |
| Oman                                  | OMN                |
| Pakistan                              | PAK                |
| Palau                                 | PLW                |
| Palestine, State of                   | PSE                |
| Panama                                | PAN                |
| Papua New Guinea                      | PNG                |
| Paraguay                              | PRY                |
| Peru                                  | PER                |
| Philippines                           | PHL                |
| Poland                                | POL                |
| Portugal                              | PRT                |
| Puerto Rico                           | PRI                |
| Qatar                                 | QAT                |
| Réunion                               | REU                |
| Romania                               | ROU                |
| Russian Federation                    | RUS                |
| Rwanda                                | RWA                |
| Saint Kitts and Nevis                 | KNA                |
| Saint Lucia                           | LCA                |
| Saint Pierre and Miquelon             | SPM                |
| Saint Vincent and the Grenadines      | VCT                |
| Samoa                                 | WSM                |
| San Marino                            | SMR                |
| Sao Tome and Principe                 | STP                |
| Saudi Arabia                          | SAU                |
| Senegal                               | SEN                |
| Serbia                                | SRB                |
| Seychelles                            | SYC                |
| Sierra Leone                          | SLE                |
| Singapore                             | SGP                |
| Sint Maarten (Dutch part)             | SXM                |
| Slovakia                              | SVK                |
| Slovenia                              | SVN                |
| Solomon Islands                       | SLB                |
| Somalia                               | SOM                |
| South Africa                          | ZAF                |
| South Korea                           | KOR                |
| South Sudan                           | SSD                |
| Spain                                 | ESP                |
| Sri Lanka                             | LKA                |
| Sudan                                 | SDN                |
| Suriname                              | SUR                |
| Svalbard and Jan Mayen                | SJM                |
| Sweden                                | SWE                |
| Switzerland                           | CHE                |
| Syria                                 | SYR                |
| Taiwan                                | TWN                |
| Tajikistan                            | TJK                |
| Tanzania                              | TZA                |
| Thailand                              | THA                |
| Timor-Leste                           | TLS                |
| Togo                                  | TGO                |
| Tonga                                 | TON                |
| Trinidad and Tobago                   | TTO                |
| Tunisia                               | TUN                |
| Türkiye                               | TUR                |
| Turkmenistan                          | TKM                |
| Turks and Caicos Islands              | TCA                |
| Uganda                                | UGA                |
| Ukraine                               | UKR                |
| United Arab Emirates                  | ARE                |
| United Kingdom                        | GBR                |
| United States                         | USA                |
| Uruguay                               | URY                |
| Uzbekistan                            | UZB                |
| Vanuatu                               | VUT                |
| Venezuela                             | VEN                |
| Vietnam                               | VNM                |
| Virgin Islands, British               | VGB                |
| Virgin Islands, U.S.                  | VIR                |
| Wallis and Futuna                     | WLF                |
| Yemen                                 | YEM                |
| Zambia                                | ZMB                |
| Zimbabwe                              | ZWE                |

## Crops

### sLUC (statistical)

The statistical pipeline covers the following 32 crops, identified by IFPRI MapSPAM crop code. "Published as" is the `commodity_id` and `commodity_name` each crop's rows carry in the emissions-factors table (see [`data.md`](data.md#3-emissions-factors-parquet)): a FAOSTAT item, or a negative code of our own where FAOSTAT has none. The two coffees share 656 and the two millets share 79, so each pair is published as one row. A crop's production is its item's FAOSTAT production, except where MapSPAM counts several items as one crop: rapeseed also takes mustard seed (292); other oil crops take olives, karite nuts, castor oil seeds, tung nuts, safflower seed, poppy seed, melonseed, linseed, hempseed and other oil seeds (260, 263, 265, 275, 280, 296, 299, 333, 336, 339); and other pulses take broad beans, dry peas, bambara beans, vetches, lupins and other pulses (181, 187, 203, 205, 210, 211).

| Crop           | MapSPAM code | Published as                        |
| -------------- | ------------ | ----------------------------------- |
| ARABICA_COFFEE | ACOF         | 656 (Coffee, green)                 |
| BANANA         | BANA         | 486 (Bananas)                       |
| BARLEY         | BARL         | 44 (Barley)                         |
| BEAN           | BEAN         | 176 (Beans, dry)                    |
| CASSAVA        | CASS         | 125 (Cassava, fresh)                |
| CHICKPEA       | CHIC         | 191 (Chick peas, dry)               |
| COCONUT        | CNUT         | 249 (Coconuts, in shell)            |
| COTTON         | COTT         | 328 (Seed cotton, unginned)         |
| COWPEA         | COWP         | 195 (Cow peas, dry)                 |
| GROUNDNUT      | GROU         | 242 (Groundnuts, excluding shelled) |
| LENTIL         | LENT         | 201 (Lentils, dry)                  |
| MAIZE          | MAIZ         | 56 (Maize (corn))                   |
| OILPALM        | OILP         | 254 (Oil palm fruit)                |
| OTHER_OILCROPS | OOIL         | -201 (OTHER_OILCROPS)               |
| OTHER_PULSES   | OPUL         | -202 (OTHER_PULSES)                 |
| PEARL_MILLET   | PMIL         | 79 (Millet)                         |
| PIGEONPEA      | PIGE         | 197 (Pigeon peas, dry)              |
| PLANTAIN       | PLNT         | 489 (Plantains and cooking bananas) |
| POTATO         | POTA         | 116 (Potatoes)                      |
| RAPESEED       | RAPE         | 270 (Rape or colza seed)            |
| RICE           | RICE         | 27 (Rice)                           |
| ROBUSTA_COFFEE | RCOF         | 656 (Coffee, green)                 |
| SESAME_SEED    | SESA         | 289 (Sesame seed)                   |
| SMALL_MILLET   | SMIL         | 79 (Millet)                         |
| SORGHUM        | SORG         | 83 (Sorghum)                        |
| SOYBEAN        | SOYB         | 236 (Soya beans)                    |
| SUGARBEET      | SUGB         | 157 (Sugar beet)                    |
| SUGARCANE      | SUGC         | 156 (Sugar cane)                    |
| SUNFLOWER      | SUNF         | 267 (Sunflower seed)                |
| SWEET_POTATO   | SWPO         | 122 (Sweet potatoes)                |
| WHEAT          | WHEA         | 15 (Wheat)                          |
| YAM            | YAMS         | 137 (Yams)                          |

### sLUC livestock (statistical)

The statistical pipeline also divides pasture's share of each cell among livestock commodities, by livestock units from Global Pasture Watch's headcounts, and cattle's share between beef and milk by the country's dairy share (see "Statistical" in [`methodology.md`](methodology.md)). "Published as" is as for the crops.

| Commodity   | Grazers                                                                            | Published as                                         |
| ----------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------- |
| BEEF_CATTLE | Cattle, less milk's part of the dairy share                                        | 867 (Meat of cattle with the bone, fresh or chilled) |
| MILK_CATTLE | Cattle, 0.85 × the country's dairy share                                           | 882 (Raw milk of cattle)                             |
| PASTURE     | The residual: buffalo, goats, horses and sheep, and pasture no grazer is mapped on | -3 (PASTURE)                                         |

### jdLUC (jurisdictional-direct)

The jurisdictional-direct pipeline (USA only) covers the following 11 crops, mapped to USDA NASS CDL crop classes. "Published as" is as for the statistical crops, and each code is the one the statistical crop of the same name publishes under.

| Crop      | USDA NASS CDL class(es)                 | Published as                |
| --------- | --------------------------------------- | --------------------------- |
| BARLEY    | BARLEY                                  | 44 (Barley)                 |
| BEAN      | DRY_BEANS                               | 176 (Beans, dry)            |
| COTTON    | COTTON                                  | 328 (Seed cotton, unginned) |
| MAIZE     | CORN                                    | 56 (Maize (corn))           |
| POTATO    | POTATOES                                | 116 (Potatoes)              |
| RICE      | RICE                                    | 27 (Rice)                   |
| SORGHUM   | SORGHUM                                 | 83 (Sorghum)                |
| SOYBEAN   | SOYBEANS                                | 236 (Soya beans)            |
| SUGARBEET | SUGARBEETS                              | 157 (Sugar beet)            |
| SUGARCANE | SUGARCANE                               | 156 (Sugar cane)            |
| WHEAT     | DURUM_WHEAT, SPRING_WHEAT, WINTER_WHEAT | 15 (Wheat)                  |

### Jurisdictional direct proxy

The proxy pipeline covers 172 of the 173 CROPGRIDS crops, each published under a FAOSTAT item with FAOSTAT's name for it. Most follow the CROPGRIDS publisher's crop table (`CROPS_matching_v17.xlsx`). Where that table names no item, or a retired one, FAOSTAT's current list gives flax (771), green broad beans (420) and jute-like fibres (782), and our judgement gives pimento (689, dry chillies and peppers) and popcorn (56, with maize). Several crops may share an item: maize and popcorn are both 56. Kapok fiber is left out (`jurisdictional_direct_proxy.EXCLUDED_CROPS`), since CROPGRIDS maps it on the same trees as kapok seed, which is 310 (kapok fruit). The full crosswalk is the proxy leg's entry in `jdluc/taxonomy.py`. Livestock is as in the statistical leg.

FAOSTAT has no item for the 16 fodder crops, so each takes a code of our own and the name the CROPGRIDS publisher gives it. They carry emissions and area, but no production and so no emissions factor. MapSPAM maps no fodder crops, so the statistical leg has no rows for them. In that leg, the emissions on land under fodder crops go to whichever MapSPAM crops share the cell, or to `UNATTRIBUTED` if none do.

| Crop         | Published as                           |
| ------------ | -------------------------------------- |
| ALFALFA      | -101 (Alfalfa)                         |
| BEETFOR      | -102 (Beets for fodder)                |
| CABBAGEFOR   | -103 (Cabbage for fodder)              |
| CARROTFOR    | -104 (Carrots for fodder)              |
| CLOVER       | -105 (Clover)                          |
| FORNES       | -106 (Forage products, other)          |
| GRASSNES     | -107 (Grasses, other)                  |
| LEGUMENES    | -108 (Legumes, other)                  |
| MAIZEFOR     | -109 (Maize for forage and silage)     |
| MIXEDGRASS   | -110 (Mixed grasses and legumes)       |
| OILSEEDFOR   | -111 (Green oilseeds for fodder)       |
| RYEFOR       | -112 (Rye grass for forage and silage) |
| SORGHUMFOR   | -113 (Sorghum for forage and silage)   |
| SWEDEFOR     | -114 (Swedes for fodder)               |
| TURNIPFOR    | -115 (Turnips for fodder)              |
| VEGETABLENES | -116 (Vegetables and roots for fodder) |

Eleven FAOSTAT crop items have no CROPGRIDS crop. Seven are co-products counted in the crop they come from: palm kernels, kapokseed, kapok fibre, cotton seed, cotton lint, cassava leaves and coir. Four are crops CROPGRIDS does not map, whose production has no area to be split by and is left out: jojoba seeds, tallowtree seeds, leeks and other alliaceous vegetables, and other pome fruits.
