# Cornerstone LUC: methodology and approach

This document is a high-level overview of the datasets and emissions methodology implemented in this repository — *what* is computed and *why*, from a scientific standpoint. It is intended to be read on its own, and links out to the deeper references where they exist:

- `architecture.md` — the system architecture and the rationale behind the tooling, storage, and pipeline design (*how* it is built and *why those choices*).
- `data.md` — how to get the data products, grids, and full schemas for the harmonized inputs, per-pixel emissions, and emissions-factor table.
- `peatland_methodology_supplement.md` — the two-part peatland emissions model.
- `cdl_glad_comparison_supplement.md` — a historical record of the GLAD-cropland restriction, which the pipeline no longer applies.
- `further_research.md` — known limitations and areas for further research.

The pipeline quantifies the land-use-change (LUC) emissions associated with agricultural commodities and allocates them to specific crops. It supports three attribution methodologies that share a single per-pixel emissions core:

- **Jurisdictional direct** — high-resolution crop maps link emissions to crops by spatial intersection. Currently **United States only** (USDA Cropland Data Layer).
- **Statistical** — where only coarse crop statistics exist, emissions are attributed in proportion to each crop's share of local cropland expansion. This leg is **global** (IFPRI MapSPAM).
- **Jurisdictional direct proxy** — emissions are attributed by each crop's share of CROPGRIDS' 2020 crop area, and FAOSTAT's national production is split among provinces by the same area. This leg is **global**.

All three legs follow the GHGP Land Sector and Removals Standard's 20-year linearly-discounted lookback, and all three roll up to World Bank administrative jurisdictions.

### At a glance

At a high level, the pipeline detects land-cover transitions and quantifies their emissions per pixel, then attributes those emissions to crops and jurisdictions to produce emissions factors — the three stages detailed in §§1–3 below.

```mermaid
graph TD
  %% external datasets — cylinders
  tcl[(GNW Hansen<br/>tree-cover loss)]
  crop[(GACED30<br/>cropland extent)]
  grass[(GPW<br/>grassland class)]
  peat[(GNW global peatlands)]
  agb[(GNW Harris AGB)]
  bgb[(Huang BGB)]
  soc[(SoilGrids OCS)]
  clim[(IPCC climate zone)]
  masks[(crop maps<br/>CDL · MapSPAM · CROPGRIDS)]
  yields[(crop yields<br/>NASS)]
  jurr[(administrative boundaries<br/>World Bank)]

  %% logic — diamonds
  transition{"detect land-cover<br/>transitions"}
  heur{"vegetation, soil &<br/>peatland carbon models"}
  interagg{"intersection & aggregation<br/>(attribution)"}

  %% derived artifacts — stadiums
  lcmap([global land<br/>conversion map])
  emitmap([global<br/>emissions map])
  ef([emissions factors])

  tcl & crop & grass --> transition --> lcmap
  lcmap & agb & bgb & soc & clim & peat --> heur --> emitmap
  emitmap & masks & yields & jurr --> interagg --> ef

  classDef raster  fill:#dbeafe,stroke:#3b82f6,color:#0b1324;
  classDef tabular fill:#fef3c7,stroke:#b45309,color:#0b1324;
  classDef vector  fill:#dcfce7,stroke:#15803d,color:#0b1324;
  classDef derived stroke-width:3px,font-weight:bold;

  class tcl,crop,grass,peat,agb,bgb,soc,clim,masks,lcmap,emitmap raster;
  class yields,ef tabular;
  class jurr vector;
  class lcmap,emitmap,ef derived;
```

**Legend.** Node **shape** encodes provenance, **fill color** encodes data format:

- **Shape** — cylinder = external dataset · stadium (bold border) = derived artifact · diamond = applied logic
- **Color** — blue = raster · amber = tabular · green = vector

A worked example of that flow on real data — soy in Matopiba, Brazil:

![Forest cleared for cropland in a few concentrated blocks of Matopiba, Brazil, when it happened, and the emissions it released beneath today's soybean](figures/soy-brazil-matopiba-methodology.png)

*Matopiba, Brazil. **Top left:** the year each converted pixel's source class ended, 2001 to 2020, darker more recent — clearance falls in a few blocks rather than advancing as a front. **Top right:** which of the five conversions fired — forest → cropland in those blocks, a band of pasture → cropland down the southern frontier where soybean is now densest, and forest → pasture and rangeland conversions scattered across the rest. **Bottom:** MapSPAM soybean area in 2000 and 2020, settling on the same blocks the top row shows converting. **Right:** the per-hectare emissions those conversions released, vegetation plus soil, before they are discounted by conversion year and before any crop is named — bright on the forest blocks and dim on the scatter, because forest carries far more carbon per hectare. The statistical leg then divides the emissions on land that became cropland among the crops that expanded locally, in proportion to each one's share of that expansion, and the emissions on land that became pasture among the herds grazing it.*

______________________________________________________________________

## 1. Datasets and grids

### Source datasets

Every input is ingested from its upstream publisher into cloud storage as tiled Cloud-Optimized GeoTIFFs (COGs, raster), FlatGeobuf (vector), or parquet (tabular), tagged with provenance metadata. The one exception is the IPCC climate zones: the IPCC's server refuses automated downloads, so they are ingested from a copy of its zip kept in the ingest bucket. One module per dataset lives under `jdluc/datasets/`. The ingestion and harmonization machinery that produces these analysis-ready copies is described in `architecture.md`.

| Dataset                            | Role                                                                                                                                      | Source                                      | Kind    |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------- |
| **GNW Hansen tree-cover loss**     | Annual year of gross tree-cover loss, 2001-2025 — the forest source, and the only dated layer                                             | GNW/Hansen GFC-2025-v1.13                   | raster  |
| **GACED30 cropland extent**        | Annual cropland extent, 2000-2024 — the cropland destination                                                                              | Zenodo (doi:10.5281/zenodo.18199675)        | raster  |
| **GPW grassland class**            | Annual grassland class, 2000-2024 — the rangeland and pasture sources, and the pasture destination                                        | Zenodo (doi:10.5281/zenodo.13890400)        | raster  |
| **Descals oil palm**               | Per-pixel oil palm planting year, 1989-2022 — the oil palm destination                                                                    | Zenodo (doi:10.5281/zenodo.13379129)        | raster  |
| **FDaP cocoa and coffee**          | Annual cocoa and coffee masks, 2018/2020/2022/2024, made at ingest from per-pixel probabilities — the cocoa and coffee destinations       | Forest Data Partnership 2026a (GCS)         | raster  |
| **GNW Harris AGB (2000)**          | Forest above-ground woody biomass                                                                                                         | GNW data-api (WHRC AGB v1.4)                | raster  |
| **Huang BGB**                      | Forest below-ground (root) biomass                                                                                                        | Figshare (doi:10.6084/m9.figshare.12199637) | raster  |
| **SoilGrids OCS (0–30 cm)**        | Soil organic carbon stock                                                                                                                 | ISRIC SoilGrids (WCS)                       | raster  |
| **GNW Global Peatlands**           | Binary peatland mask                                                                                                                      | GNW data-api (`gfw_peatlands` v20230315)    | raster  |
| **IPCC climate zones**             | Climate domain per pixel (drives IPCC factors)                                                                                            | IPCC, via a copy in the ingest bucket       | raster  |
| **USDA NASS CDL**                  | US per-pixel crop identity, 2020–2025 (jurisdictional-direct leg)                                                                         | USDA Cropland Data Layer                    | raster  |
| **IFPRI MapSPAM**                  | Global per-crop physical area + production, 2000/2005/2010/2020 (statistical leg)                                                         | Harvard Dataverse                           | raster  |
| **USDA NASS QuickStats**           | State-level crop yields (jurisdictional-direct production)                                                                                | NASS QuickStats API                         | tabular |
| **World Bank Official Boundaries** | Admin-0/1/2 jurisdiction polygons                                                                                                         | World Bank                                  | vector  |
| **FAOSTAT Production, livestock**  | National livestock stocks, carcass-weight meat production, and cattle's milking cows and raw milk production (statistical and proxy legs) | FAO bulk download                           | tabular |
| **FAOSTAT Livestock Patterns**     | National livestock units per head of each grazer (statistical and proxy legs)                                                             | FAO bulk download                           | tabular |
| **FAOSTAT Production, crops**      | National crop production and harvested area (proxy leg's crop production; validation yardstick)                                           | FAO bulk download                           | tabular |
| **GLAD GLCLUC v2**                 | Land cover / land-use time series (2000–2020) — ingestable, not read by the emissions core                                                | GLAD/Hansen GeoTIFFs                        | raster  |
| **GPW livestock headcount**        | Annual livestock heads per hectare, 2000/2005/2010/2020 (statistical and proxy legs)                                                      | Zenodo (doi:10.5281/zenodo.17491242)        | raster  |
| **CROPGRIDS crop area**            | Physical area (not harvested area) of 173 crops in 2020, at 0.05° (jurisdictional-direct proxy leg)                                       | Figshare (doi:10.6084/m9.figshare.22491997) | raster  |

The first ten rasters feed the per-pixel emissions core. CDL, MapSPAM and CROPGRIDS feed the jurisdictional-direct, statistical and proxy legs respectively, and the statistical and proxy legs also read GPW livestock and FAOSTAT's livestock tables for their livestock commodities. NASS yields, FAOSTAT's crop table and World Bank boundaries are joined downstream when building emissions factors.

GLAD GLCLUC is ingested but feeds no leg, and is listed so the inventory matches `datasets.DatasetName`. FAOSTAT's crop table gives the proxy leg its crop production — the global analogue of NASS QuickStats — so the validation tooling reads it only for what it says about the anchors, and measures no leg's production against it (see `validation.md`). FAOSTAT's livestock table prices the livestock commodities' production in the statistical and proxy legs, and gives each country the dairy share that divides cattle between beef and milk. GLAD GLCLUC is the land-cover series the emissions core read before the three annual layers replaced it, kept ingestable because the comparisons in `further_research.md` measure against it. GPW livestock is Global Pasture Watch's FAOSTAT-adjusted annual headcount of buffalo, cattle, goats, horses and sheep. CROPGRIDS (Tang et al. 2024) combines 27 gridded crop maps, subnational statistics for 52 countries and FAOSTAT's national totals into each crop's 2020 crop area, the land the crop covers, in hectares per cell.

GPW grassland is native to the GLAD tile grid: its published mosaics are 0.00025° with pixel edges on whole degrees, so a ten-degree tile is a windowed read at an integer offset with no resampling. Its dominant-class band separates cultivated grassland from natural/semi-natural grassland and, new in v2, open shrubland — a split the land-cover series it replaced could not express, since those codes encode cover fraction rather than vegetation type. Reported F1 from five-fold spatially blocked cross-validation is 0.64 for cultivated and 0.76 for natural/semi-natural; both are v1 figures, and open shrubland arrives in v2-beta unvalidated.

Descals oil palm is one of three per-crop extent layers, beside FDaP's cocoa and coffee, and the only one that dates its own pixels: each 30 m pixel holds the year the plantation standing in 2021 was established, 0 where there is no oil palm. **It is read as extent, not as a date.** A pixel is an oil palm destination where its planting year is non-zero and no later than the assessment year; dating stays with tree-cover loss and the last grassland departure, as for every other conversion. The planting year does not date one, because a replant reads as the year it was replanted rather than as the year the land was first cleared — it bounds when the current crop was established, not when conversion happened. The upper bound is what tests the destination at the assessment year: a plantation established after 2020 is not yet evidence of what an earlier clearance was for, which excludes 2.2% of mapped palm globally. Extent accuracy is high on industrial plantations (producer's 91.0 ± 2.5%, user's 91.8 ± 1.2%) and much weaker on smallholders (71.4 ± 0.7% and 72.4 ± 1.8%); the planting year itself carries an RMSE of 2.65 years against field data. The publisher screens globally and then publishes only the 609 hundred-kilometre cells where oil palm was found, so 232 of the 280 ten-degree tiles touch no cell and are not ingested at all; a reader that opts into missing tiles sees them as zero, which is the right answer here, but it is the screen's recall that answers rather than a per-pixel classification. The companion 10 m industrial-versus-smallholder extent layer from the same record is not ingested: its palm footprint agrees with the planting-year layer to within 0.4%, so the only thing it adds is the two-way split.

The FDaP masks are the cocoa and coffee destinations between 24°S and 24°N, read at the assessment year; `jdluc/datasets/fdap.py` describes how ingest thresholds them. Harmonize subsamples the 10 m masks onto the GLAD tile grid by nearest, which keeps their area.

MapSPAM is the newest addition and the one that makes the statistical leg possible: it downscales sub-national crop statistics to a ~10 km (5 arc-minute) grid via a cross-entropy allocation, publishing physical area and production per crop for 2000, 2005, 2010, and 2020 (note: **no 2015 snapshot**). Its crop taxonomy is coarser in earlier years (the 2000 snapshot reports only 21, partly grouped, crops), which the statistical leg reconciles to a common per-crop taxonomy before use (see §3).

### Assessment years

The pipeline produces emissions factors for the assessment years 2020, 2022 and 2024 (`emit.ASSESSMENT_YEARS`, chosen with `--assessment-year`, which can be repeated, 2020 by default). The dated layers bound them: the 20-year lookback needs tree-cover loss and GPW grassland in every one of its years, the destinations need GACED30 and FDaP in the assessment year itself, and FDaP is published for even years only. The jurisdictional-direct leg also reads the CDL in the assessment year.

Ingest and harmonize keep every year of each layer, so every assessment year reads the same harmonized tiles; only `emit` and the stages after it depend on the year. Some inputs have no snapshot after 2020, so a later assessment year holds them at their latest:

| Input            | Held at                          | Where it is read                                                                                                            |
| ---------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Descals oil palm | The plantations standing in 2021 | The oil palm destination, which takes every plantation established by the assessment year                                   |
| MapSPAM          | 2020                             | Statistical leg: conversions after 2020 take the 2010→2020 expansion shares, and crop area and occupation shares are 2020's |
| GPW livestock    | 2020                             | Statistical and proxy legs: grazing shares and herds                                                                        |
| CROPGRIDS        | 2020                             | Proxy leg: crop-area shares, with the pasture fraction read in the same year                                                |

The production windows follow the year instead: the direct leg's NASS yields, the statistical and proxy legs' FAOSTAT production and their dairy share are averaged over the 4 years ending at the assessment year (2017–2020 for 2020).

### Three grids

Every source is ingested in `EPSG:4326` and resampled onto one of three common grids, depending on which stage consumes them:

- **GLAD tile grid** — `EPSG:4326` at 0.00025° (~30 m), tiled on the 10° graticule. Everything in the emissions core and the jurisdictional-direct leg lives here.
- **MapSPAM grid** — the coarser ~10 km MapSPAM resolution. The statistical leg downsamples per-pixel emissions to this grid to match the resolution of the MapSPAM crop statistics, rather than implying a 30 m precision the underlying crop data does not have.
- **CROPGRIDS grid** — 0.05° (~5.5 km), which the proxy leg downsamples to likewise.

The choice of the GLAD tile grid as the common backbone, and the mechanics of resampling every source onto it one 10° tile at a time, are covered in `architecture.md`.

______________________________________________________________________

## 2. Quantifying emissions

The emissions core (`emit.py`) computes **per-pixel LUC emissions**, dated by conversion year, on the GLAD tile grid, independent of any crop. This single layer feeds both attribution legs.

### Cataloguing transitions

Three annual layers decide what happened on a pixel, each answering one question. **Hansen tree-cover loss** gives the year a pixel lost its forest, and is the only dated layer. **GACED30** gives annual cropland extent. **Global Pasture Watch** gives an annual grassland class — cultivated, natural/semi-natural, or open shrubland.

A pixel's **source** is forest where tree-cover loss falls inside the lookback. Otherwise it is the grassland class the pixel most recently left: rangeland (natural or open shrubland) or pasture (cultivated grassland), whichever departure is the later. A tree-cover loss outranks a grassland departure, so a pixel that lost forest is never also charged grassland carbon.

A pixel's **destination** is read at the assessment year alone. It is cropland where any of four layers claims it: Descals maps oil palm planted by the assessment year, FDaP's cocoa or coffee mask for the assessment year holds it, or GACED30 calls it cropland in the assessment year. Otherwise it is pasture where Global Pasture Watch calls it cultivated grassland in the assessment year. Cropland outranks pasture, so the resolved destinations are disjoint, and that is the only order: the cropland layers are combined rather than ranked. Every layer that claims a pixel is recorded in the emitted `destination-dataset` band, so a pixel several layers claim stays visible.

Source and destination together name one of five conversions, each releasing the pools its row and column carry:

|                                           | **→ cropland** (Descals, FDaP or GACED30 at the assessment year) | **→ pasture** (GPW cultivated at the assessment year) |
| ----------------------------------------- | ---------------------------------------------------------------- | ----------------------------------------------------- |
| **forest →** (dated by tree-cover loss)   | forest biomass + mineral soil                                    | forest biomass                                        |
| **rangeland →** (dated by last departure) | grassland biomass + mineral soil                                 | grassland biomass                                     |
| **pasture →** (dated by last departure)   | grassland biomass + mineral soil                                 | *churn, not a conversion*                             |

A pixel matching none of these emits nothing — there is no default row to fire on it. Pasture that stays pasture is churn rather than conversion, and rangeland that becomes natural rangeland again is not a conversion to any commodity. The soil column is where a pasture destination differs: it leaves the ground at its grassland reference state, so the mineral term is accounted and zero rather than absent, and on peat the drainage pulse replaces that term rather than adding to it (§ Carbon stocks and fluxes).

**No two layers are ever required to agree on a year**, which is the most counter-intuitive choice here and is deliberate. Dating belongs to tree-cover loss where the source is forest and to the last grassland departure otherwise; the destination is only ever tested at the assessment year. Requiring the destination layer to confirm the conversion in the same year — or even inside the same five-year span — discards the large majority of identified forest losses, because a cleared pixel takes years to read as cropland or pasture in a 30 m annual classification.

Two static per-pixel attributes are also catalogued: a binary **peatland** flag and the **IPCC climate domain**. The climate data behind the domain cover only the 0.5° cells they count as land, so cells holding small islands or a strip of coast can have no domain. At ingest, each such cell takes the domain of the nearest cell that has one, if that cell lies within two cells (about 110 km at the equator); this reaches all the cropland CROPGRIDS maps in such cells. Land farther out, on remote islands, keeps no domain, so every term looked up by domain is zero there.

### Carbon stocks and fluxes

For each emissive transition, emissions are the sum of carbon lost from vegetation and soil. Each carbon pool is either read from a harmonized source layer or looked up from published factors; refer to `emit.py` for the specific values.

1. **Vegetation carbon**

   - Above-ground biomass — Harris et al. (2021) for forests.
   - Root (below-ground) biomass — Huang et al. (2021), with a root-to-shoot-ratio fallback where Huang data is missing.
   - Dead organic matter (dead wood + litter) — forests only, estimated as a fraction of above-ground biomass following UNFCCC CDM AR-TOOL-12. IPCC Tier 1 treats non-forest dead organic matter as zero, so it is excluded for grassland/shrubland.
   - Grassland vegetation (above- and below-ground together) — a climate-domain lookup keyed on the class the pixel left. Natural grassland and open shrubland take the BLUE bookkeeping model's density (Hansis et al., 2015). Cultivated grassland (pasture, including pasture → cropland) takes the IPCC 2006 Tier 1 total non-woody biomass (Vol 4, Table 6.4) at IPCC's carbon fraction for herbaceous dry matter, as Orbae's v2.3 methodology does. Table 6.4 has no tropical montane row, so a montane pasture source takes the BLUE value.

   Forest conversions differentiate all three vegetation pools; rangeland and pasture use a single combined vegetation-carbon value. Each conversion releases the whole of its source stock: there is no destination stock to subtract, because the five conversions name the pools they release rather than differencing two land classes.

2. **Soil organic carbon**

   - Mineral soils — the IPCC 2019 Tier 1 stock-change method (Vol 4, Ch 5) applied to the SoilGrids 0–30 cm stock, using land-use-change factors keyed on the destination and climate domain. A pasture destination leaves the soil at its grassland reference state, so its land-use and management factors are both 1.0 and the mineral term is accounted and zero rather than absent. The lost carbon also releases nitrogen, at a carbon-to-nitrogen ratio of 15, and 1% of that nitrogen is emitted directly as nitrous oxide (IPCC 2019, Vol 4, Ch 11, Eq. 11.8 and the aggregated EF1 of Table 11.1). This one factor applies everywhere, flooded rice included, and leaves out the indirect emission from leaching; it adds 7.8% to the term's CO₂.
   - Peatland — a two-part model calibrated to the IPCC 2013 Wetlands Supplement: an initial drainage **pulse** (discounted over time as a transition) plus a flat annual **occupation** emission that continues for as long as the peatland stays under cultivation. The derivation is in `peatland_methodology_supplement.md`.

**Greenhouse gases.** Vegetation carbon is counted as CO₂ only (carbon × 44/12). Mineral soil adds its nitrous oxide (above), and the peatland pulse and occupation emission include CO₂, methane and nitrous oxide. Gases other than CO₂ are converted to CO₂e with AR6 100-year global warming potentials.

### Allocation to crop years (GHGP linear discounting)

All fluxes are first computed as if the conversion were instantaneous, then allocated over time using the 20-year linearly-discounted lookback prescribed by the GHGP Land Sector and Removals Standard (§7.2.1): the more recently a conversion occurred, the more heavily its emissions are weighted. A conversion is dated to the year its source class ended and takes that year's linear amortization factor from the LSR Guidance (Table 7.11; `get_year_to_linear_discount_weight` in `emit.py`): 9.75% for the assessment year, falling 0.5 points a year to 0.25% nineteen years before it (2001 for the 2020 assessment), summing to 100% over the window. `emit` writes the emissions undiscounted beside their year, and each leg discounts every pixel by its own year before clipping or downscaling it.

The per-pixel result is the discounted conversion emissions plus the current year's peatland occupation emissions, an annual flux that is not discounted, scaled by pixel area. This same temporal ramp is shared by both attribution methodologies.

### What the emissions layer contains

Every unit of gross land-carbon decrease inside the lookback falls into one of six buckets. The first two are what the layer charges; the next three are reported beside it and reconcile with the first two to the gross total; the last is out of frame.

| #   | Bucket                                             | What is in it                                                                                                                                             |
| --- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Charged, attributed to a commodity**             | The five conversions, where a destination resolved                                                                                                        |
| 2   | **Charged, no commodity named**                    | Cropland or pasture at the assessment year that no modeled commodity takes, mostly land used for crops or grazing this pipeline does not model            |
| 3   | **Dropped: attributable, no destination evidence** | Source carbon whose pixel neither layer claims at the assessment year — the majority of tropical forest-loss carbon                                       |
| 4   | **Dropped: attributable, no destination layer**    | Tree crops other than oil palm, cocoa and coffee, plantation forest for timber and pulp, mangrove → aquaculture, and peat drainage riding on any of these |
| 5   | **Dropped: emissive, attributable to nobody**      | Forest → built-up, and forest → natural rangeland                                                                                                         |
| 6   | **Out of frame**                                   | Clearance before the lookback opens; degradation short of clearing the stand; regrowth, which the LSRS treats as a removal rather than a reduction        |

Buckets 3 to 5 are published per pixel as `dropped-emissions`, deliberately apart from the vegetation and soil emissions bands so that no total silently contains carbon charged to nobody. In the attribution tables, buckets 3 to 5 are the `DROPPED` row and bucket 2 is the `UNATTRIBUTED` row (see "Rows that name no commodity" in §3).

The claim this supports, restricted to conversions that are both emissive and attributable to a commodity: **complete for annual-cropland, oil palm, cocoa, coffee and pasture destinations, and blind to every other woody and aquatic commodity destination**. Oil palm, cocoa and coffee are the woody perennials with a dedicated destination layer, cocoa and coffee between 24°S and 24°N, where FDaP maps them; coconut, rubber, tea and plantation timber have none here and remain in bucket 4. Buckets 3 and 4 are conformance gaps rather than scoping preferences — LSRS Requirement 11 names tree crops and plantation forest explicitly. Bucket 5 is a legitimate scope choice, since neither destination is attributable to a commodity, but both are still reported.

______________________________________________________________________

## 3. Attribution and emissions factors

Attribution turns the crop-agnostic per-pixel emissions layer into per-(jurisdiction, commodity) totals, and then into emissions factors. `attribute.py` dispatches each country to one of three methodologies, fanning out over the ten-degree tiles that country touches and summing the per-tile partials (see [`coverage.md`](coverage.md) for the full country list and the territorial extent rule), and `trace.py` converts the rollups into the final emissions-factor table. All three legs clip to provincial (World Bank admin-1) polygons.

### Shared framing

All three legs quantify and allocate LUC emissions to a crop from a specific region in the same way. The crop's sourcing year is specified and a 20-year lookback window is defined, then that window is split into spans for which land use is known at both the start and end. Within each span, conversions from high- to low-carbon-density states are identified and the associated carbon emissions are quantified (§2), attributing them to all production within the lookback window. To more strongly penalize production that follows land conversion more quickly, emissions are discounted using a linear temporal ramp. Because this step operates independently on every pixel, it applies globally and is shared by all three methodologies.

### Rows that name no commodity

Each jurisdiction's table, in every leg, has two rows that are not commodities: `DROPPED` and `UNATTRIBUTED`. Neither has a production figure, so neither has an emissions factor, and neither changes any crop's factor. They are easy to mix up. The difference is whether their emissions count toward the jurisdiction's emissions total, which is the jurisdiction's discounted conversion emissions plus its peatland occupation emissions:

- **`DROPPED` does not count toward the total.** It is carbon released by clearing forest or grassland where, as far as our maps show, the land did not become cropland or pasture: for example, it was built on, or it became a tree crop we have no map for (§2, buckets 3 to 5). Its row has only a total, `emissions_mt`.
- **`UNATTRIBUTED` counts toward the total.** It is emissions from land that did become cropland or pasture, but that none of the commodities we model takes, mostly land used for crops or grazing we don't model (§2, bucket 2). Its row breaks the emissions down the same way a commodity row does.

So the commodity rows plus `UNATTRIBUTED` add up to the emissions total, and `DROPPED` is extra, on top of it. What ends up in `UNATTRIBUTED` differs between the legs, and each leg's section below says what it is.

### Jurisdictional direct (`jurisdictional_direct.py`)

Direct attribution is possible when the spatial resolution is high enough to unambiguously link emissions to specific crop production through spatial intersection. Where such traceability is available, the emissions factor is reduced by summing attributed emissions within the traced region and dividing by total production in that region — an aggregation that works for individual fields as well as district-, provincial-, and national-level jurisdictions.

Concretely, for each (jurisdiction, crop):

1. Clip the per-pixel emissions to the admin-1 polygon.
2. Mask to the crop's CDL codes (via the `Crop` enum).
3. Sum emissions (including the forest- and peatland-conversion components), crop hectares, peatland crop hectares, and peatland-occupation emissions over the masked pixels.

A crop's row covers only the pixels the crop map assigns to that crop, and it never includes emissions from peat drained under pasture, even where the crop map puts the crop on the same pixel. Everything else goes to `UNATTRIBUTED`: all emissions on pixels the crop map does not assign to a crop we model, and all emissions from peat drained under pasture.

Because direct attribution relies only on **current** production, production is later computed as crop area × NASS QuickStats yield (the state-level mean over the 4 years ending at the assessment year), converting NASS's reported yield per acre to kg/ha. NASS publishes that yield in four units — bushels, pounds, hundredweight and short tons per acre — and which one applies is a property of the commodity, so `usda_nass_quickstats.CropSeries` carries the unit and its weight per crop. The bushel weights are marketing bushels, from table 6 of USDA Agricultural Handbook 697 (ERS, June 1992), rather than the grading test weights of 7 CFR 810, which are a different quantity. Cotton is the one crop whose published yield is not the harvested crop: NASS reports ginned lint where MapSPAM and FAOSTAT carry seed cotton, so the lint yield is divided by a lint fraction of 0.36. This leg currently asserts `iso_3166 == "USA"`, since CDL is US-only.

### Statistical (`statistical.py`)

When crop production is only available at low spatial resolution, spatial intersection is ambiguous and a statistical model is needed instead. The assumption is that emissions are driven by agricultural expansion: within a coarse spatial cell, emissions on land that became cropland are attributed to each crop in proportion to its share of crop expansion (retractions are ignored), and emissions on land that became pasture to the herds grazing it. Whereas direct attribution relies only on current production, the statistical leg is estimated from multiple spans — the emissions factor is reduced over a traceability region by summing attributed emissions across spans and dividing by FAOSTAT's production, again aggregating to district-, provincial-, or national-level jurisdictions.

Concretely:

1. Discount each pixel's emissions by its conversion year and downsample them to the MapSPAM ~10 km grid — forest and grassland conversion emissions and the peat drainage pulse, each split by destination (cropland or pastureland) into one band per MapSPAM span holding the conversion year, the cropland and pastureland peatland-occupation bands, and pasture extent at each MapSPAM snapshot.
2. For each MapSPAM span, compute each crop's **expansion** and its **share** of crop expansion in that cell. A crop's expansion is the positive change in its MapSPAM physical area. MapSPAM has no 2015 snapshot and none after 2020, so conversions from 2011 onward all take the 2010→2020 expansion. The total is built by clipping each crop's own movement, exactly as its numerator is, so the shares sum to **at most** one.
3. Attribute each span's discounted conversion emissions by destination: what became cropland to crops by that span's expansion share, and what became pasture to livestock by their 2020 grazing share (below).
4. Divide by each commodity's production: FAOSTAT's national production over the 4 years ending at the assessment year, split among provinces by MapSPAM 2020 physical area (described below).

**Conversion emissions are divided by destination before they are shared.** Grazing land is inside the boundary the LSRS draws, and forest cleared for pasture emits whether or not a crop ever follows, so pasture carries its own conversions. Each span's forest, grassland and peat conversion emissions are split on the 30 m grid by what each converted pixel became, cropland or cultivated grassland, and each half goes only to the commodities of its own land class. The cropland half goes to crops by each crop's share of crop expansion, so pasture expanding beside them takes none of it; where no crop expanded in the span, it goes to `UNATTRIBUTED`. The pastureland half goes whole to the livestock commodities, whatever the crops did, so none of it is discarded. The external references divide a cell's emissions by the expansion of cropland and cultivated pasture together; this leg divides each destination's emissions separately, as the proxy leg does.

The pastureland half is divided among livestock commodities by grazing pressure in 2020, the same in every span. Each species' livestock units per hectare are its Global Pasture Watch headcount density times its country's livestock units per head, as FAOSTAT Livestock Patterns counts them: FAO's coefficient for the country's region (FAO, 2011), fixed over time, and recovered as the median over the years of Livestock Patterns' stocks in livestock units over FAOSTAT Production's stocks in heads. Cattle take 0.50 to 1.00 by region, horses 0.40 to 0.80, buffalo 0.50 to 0.70, and sheep and goats 0.10 almost everywhere; a species FAOSTAT gives none, such as South America's buffalo, counts none. Cattle's fraction of the cell's units is divided between `BEEF_CATTLE` and `MILK_CATTLE` (below). `PASTURE` keeps the rest: the units of species no commodity names, and all of pasture's share where no grazer is mapped. Within a cell, every livestock unit is taken to graze an equal slice of the pasture. Dividing the pool rather than measuring each grazer's own expansion means a shift between grazers on unchanged pasture is not read as new pasture, and no crop's share depends on the herd.

**Cattle's share is divided between beef and milk by the country's dairy share.** The dairy share is FAOSTAT's milking cows over its cattle stocks, both in heads and averaged over the 4 years ending at the assessment year. Milk takes 85% of that part of cattle's units and beef the rest, so `MILK_CATTLE` takes 0.85 × the dairy share of cattle's fraction and `BEEF_CATTLE` the remainder. The 85% is the International Dairy Federation's biophysical allocation between milk and the live weight a dairy farm sells (IDF, 2022, section 5.4.2), at its worked example's 0.851 (appendix 10.5); its formula needs each dairy herd's live-weight sales, which FAOSTAT does not report, so one factor serves every country. The split applies to conversion and occupation alike. Beef is all cattle meat, so the culled cows and surplus calves a dairy herd sells are beef production, and the dairy herd's meat takes the 15% that milk leaves. The dairy herd counts milking cows only: the heifers and bulls it raises stay with beef.

`BEEF_CATTLE`'s and `MILK_CATTLE`'s production both rest on the cattle GPW maps in cells holding any cultivated grassland, in 2020, priced at FAOSTAT's national output per standing head over the 4 years ending at the assessment year: meat production (carcass weight, bone in) over cattle heads for beef, and raw milk production over cattle heads for milk. A cell's herd counts whole rather than weighted by the pasture fraction, since it grazes the cell's pasture rather than standing in its forest or cropland, and herds in cells without mapped pasture — feedlots, rangeland — earn no production. Production therefore sits where the herd grazes, as a crop's sits where it grows, and follows the same standing herd the grazing split does. The carcass carries all of beef's emissions — offal, fat and hides take none. The simplifications still open — GPW's herd against FAOSTAT's, one national rate per head, herds off mapped pasture, and a national dairy share counting milking cows only — are measured in "Livestock attribution rests on national rates" and "The dairy share is national and counts milking cows only" in `further_research.md`. `PASTURE` carries area but no production, so no emissions factor is published for it.

Peatland occupation is a flux on land drained *now*, unrelated to expansion, so a crop takes it by its share of MapSPAM cropland at 2020, and a livestock commodity by its 2020 grazing share, as for conversion. The two occupation bands keep the crop and pasture halves apart: the split is made on the 30 m grid, where cropland and cultivated grassland are separable, so nothing has to assume how peat, pasture and cropland sit relative to one another inside a 10 km cell.

**Emissions that no modeled commodity takes are reported, not handed to other commodities.** This leg divides a cell's emissions by each commodity's share of the cell, and those shares add up to less than one wherever the cell holds crops this leg does not model — citrus, cocoa, rubber, vegetables and ten others. The part left over goes to the `UNATTRIBUTED` row. That happens with conversion emissions, which are shared by expansion, and with peat occupation, which is shared by area. It also happens where a cell has no crop expansion to share by: wherever no crop grew in a span, everything converted to cropland goes to `UNATTRIBUTED`. That conversion may be gross change hidden by net area change, or disagreement between the input maps, so the row's amount does not by itself identify the crop responsible. Pasture leaves nothing over, because `PASTURE` takes whatever no named herd grazes. Handing the leftover to the crops we do model would charge them for land that other crops took, so it is kept apart, and each crop's factor is unaffected by it. Its largest single source is described in "Emissions attributed to no crop are reported rather than spread over the modeled crops" in `further_research.md`.

This leg is global; MapSPAM crops are modeled with a broader `Crop` enum (maize, soybean, wheat, rice, oil palm, coffee, and more; see `statistical.py`), and livestock with the `Livestock` enum (`BEEF_CATTLE`, `MILK_CATTLE` and the residual `PASTURE`).

**Reconciling MapSPAM's crop taxonomy.** Because MapSPAM's crop list is coarser in 2000 than in later years, any crop that appears only in the finer later-year taxonomy must be recovered from its 2000 group. The 2000 group total is decomposed into its constituent crops, assuming each constituent's within-group share matches its share of the group pooled over the later snapshots (`DECOMPOSITION_REFERENCE_YEARS`, 2005/2010/2020). Pooling rather than deferring to the nearest year is deliberate: a pixel the 2000 snapshot places a group in but 2005 does not is an inconsistency between MapSPAM's own releases, not a crop that arrived later.

Physical area is split by each constituent's pooled share of the group's area, so all spans speak a single crop taxonomy.

Where no reference year places the group in a pixel there is no basis for a split at all. Two of the six 2000 groups have a catch-all constituent (`GROUP_TO_RESIDUAL_NAME`: "other oil crops" and "other pulses"), which absorbs the whole unattributable remainder rather than handing a slice to every named sibling. The other four have none, so the total is split evenly across constituents as a last resort. That last resort is not rare: measured across the MapSPAM snapshots it divides 18.1 Mt of 2000 production and 4.84 Mha of area — about 7.7% of the four affected groups — among crops that may not grow in the pixel at all. Its effect on a finished factor is nonetheless bounded well under a percent, because the 2000 snapshot is the only thing the decomposition touches, and it reaches only the emissions numerator, through the 2000→2005 expansion shares, which carry 6.25% of the amortization weight for assessment year 2020 and 0.25% for 2024. See "MapSPAM's 2000 snapshot is a different release and falls back to an even split" in `further_research.md`.

The crops this leg does not model are compared between snapshots as one total. MapSPAM 2020 is the first snapshot to name citrus, onion, rubber and tomato, which 2005 and 2010 count inside tropical fruit, vegetables and rest of crops (`NEWLY_NAMED_CROP_TO_EARLIER_GROUP_NAME`), so rubber taking up land that 2010 counted as rest of crops is not expansion.

**Tropical woody-perennial factors other than oil palm, cocoa and coffee are lower bounds.** GACED30 admits woody crops in principle, but measured against independent references it recovers only a small fraction of them — 1.1% and 0.3% of mapped oil palm on two Riau windows — so a woody perennial with no layer of its own is one of the destinations bucket 4 above is blind to, and the conversion emissions reaching coconut and rubber are far below what external references report. Those crops' factors should be read as lower bounds rather than estimates until a per-crop destination layer supplies what the general cropland mask cannot. Oil palm has one, and cocoa and coffee have FDaP's between 24°S and 24°N; `further_research.md` covers the mechanism for the rest, and separately a smaller allocation gap specific to oil palm. The asymmetry worth naming is that MapSPAM's expansion denominator *does* see these crops, so they dilute every other crop's share in the cells they grow in while collecting almost none of the emissions themselves.

**Production.** A crop's production is its FAOSTAT item's national production averaged over the 4 years ending at the assessment year (2017–2020 for 2020), split among the country's provinces by their share of the country's MapSPAM 2020 physical area, as the proxy leg splits it by CROPGRIDS area. Crops that share an item, such as arabica and robusta coffee, split it by their area together. Where MapSPAM counts several FAOSTAT items as one crop, the crop takes all of their production: rapeseed takes mustard seed as well, and other oil crops and other pulses take the items MapSPAM's documentation lists for them (Yu et al., 2020, supplement Table S3; the items are in [`coverage.md`](coverage.md)). A commodity's hectares are its 2020 area too: MapSPAM 2020 physical area for a crop, and its grazing share of 2020's pasture for a livestock commodity.

Because production is split by area, every province of a country has the country's yield for a crop, though MapSPAM's own yields differ between provinces. National factors do not depend on the split. Emissions span the 20-year lookback while production covers the last 4 years, so a crop that expanded early in the window and then contracted carries those emissions against its current production. A province with emissions but no MapSPAM 2020 area for the crop has no production and no provincial factor, and its emissions count toward the national row; a country with emissions but no FAOSTAT production in the window has no factor for the crop. As in the proxy leg, a crop's hectares are physical area while FAOSTAT counts every harvest, so `yield_kg_per_ha` reads above FAOSTAT's yield per harvested hectare for crops grown more than once a year.

### Jurisdictional direct proxy (`jurisdictional_direct_proxy.py`)

Each pixel's emissions are split by the land class it became, cropland or pasture, and averaged onto the CROPGRIDS grid. In each cell, each crop takes its share of the 2020 CROPGRIDS crop area of what cropland is charged, and each livestock commodity takes its 2020 grazing share, as in the statistical leg, of what pasture is charged. CROPGRIDS has one year, so every span is divided by the same shares. A crop's hectares are its CROPGRIDS crop area, and `UNATTRIBUTED` is cropland's charge in cells with no CROPGRIDS crop.

Production is joined in `trace.py`, from FAOSTAT's means over the 4 years ending at the assessment year (2017–2020 for 2020), the same years the direct leg averages NASS yields over. `trace.py` stops rather than average fewer years when a year of the window is missing. A crop's is its FAOSTAT item's national production, split among the country's provinces by their share of the country's CROPGRIDS crop area, over every crop that shares the item. `BEEF_CATTLE`'s and `MILK_CATTLE`'s are the cattle GPW maps in 2020 in cells holding any cultivated grassland, times FAOSTAT's national meat or milk per standing head, and cattle's grazing share is divided between them by the dairy share, both as in the statistical leg. FAOSTAT production where CROPGRIDS maps none of the item in that country has no province to go to; `trace.py` logs it and leaves it out, and logs CROPGRIDS area with no FAOSTAT production too. A crop's hectares are physical area while FAOSTAT counts every harvest, so `yield_kg_per_ha` reads above FAOSTAT's yield per harvested hectare for crops grown more than once a year, rice above all.

### From rollups to emissions factors (`trace.py`)

`trace.py` takes the attribution rollup and derives the emissions factor identically for all three methodologies — the only methodology-specific step is where production comes from (NASS yield × area for direct; for the statistical and proxy legs, FAOSTAT's national production split by the leg's crop area for crops and GPW heads × FAOSTAT meat or milk per head for livestock, as above). It then maps each leg's own commodity names onto FAOSTAT item codes (`jdluc/taxonomy.py`), so the legs share one vocabulary, and adds together the rows that share a code, such as MapSPAM's arabica and robusta coffee. Each FAOSTAT item takes its name from FAOSTAT's crop or livestock table. The emissions factor is then:

```
emissions_factor_kgco2e_per_kg = Σ emissions / Σ production
```

Provincial (admin-1) rows are then summed up to national (admin-0) totals. The final output is a `pandas.DataFrame` indexed by `(admin_level, admin_id, commodity_id, methodology)` with the commodity's name, crop hectares, peatland crop hectares, emissions (with the forest, grassland, peatland-conversion and peatland-occupation components broken out), production, and the emissions factor; see `data.md` for the full column schema. The full stage-by-stage pipeline that produces this table, and how its outputs are cached, is described in `architecture.md`.

______________________________________________________________________

## Supporting documents

Primary datasets and standards this methodology depends on. Exact values, factors, and codes referenced above live in the source code.

**Land cover & carbon-stock datasets**

- Gross tree-cover loss — Hansen et al. (2013), served as Global Nature Watch GFC-2025-v1.13. https://doi.org/10.1126/science.1244693
- Annual cropland extent — GACED30, Chen et al. (2026) dataset, described in Liao et al. (2026). https://doi.org/10.5281/zenodo.18199675
- Annual grassland class — Global Pasture Watch, Parente et al. (2025), v2-beta; the concept DOI resolves to the latest of the series. https://doi.org/10.5281/zenodo.13890400
- GLAD GLCLUC v2 land cover — Potapov et al. (2022). https://doi.org/10.3389/frsen.2022.856903
- Forest above-ground biomass — Harris et al. (2021). https://doi.org/10.1038/s41558-020-00976-6
- Forest root biomass — Huang et al. (2021). https://doi.org/10.5194/essd-13-4263-2021
- Soil organic carbon stock — ISRIC SoilGrids.
- Peatland extent — Global Nature Watch Global Peatlands.
- Climate domain — IPCC climate zones 1985-2015, Audebert et al. (2021): an updated version of Figure 3A.5.1 in Volume 4, Chapter 3 of the IPCC 2019 Refinement, made with the decision tree in its Figure 3A.5.2. https://www.ipcc-nggip.iges.or.jp/faq/img/IPCC_Climate_Zones_Map_raster.zip

**Commodity & jurisdiction datasets**

- US per-pixel crop identity — USDA NASS Cropland Data Layer (CDL).
- Global per-crop area & production — IFPRI MapSPAM.
- Livestock headcount — Global Pasture Watch, Parente et al. (2026), FAOSTAT-adjusted, v1-rc. https://doi.org/10.5281/zenodo.17491242, https://doi.org/10.5281/zenodo.17494177
- National livestock stocks, carcass-weight meat production, and cattle's milking cows and raw milk production — FAOSTAT Production (QCL).
- National livestock units per head — FAOSTAT Livestock Patterns (EK).
- US crop yields — USDA NASS QuickStats.
- Jurisdiction boundaries — World Bank Official Boundaries.

**Methodological standards**

- Emissions allocation — GHG Protocol Land Sector and Removals Standard.
- Mineral-soil stock change — 2019 Refinement to the 2006 IPCC Guidelines, Vol 4, Ch 5.
- Peatland emissions — 2013 IPCC Wetlands Supplement.
- Dead organic matter — UNFCCC CDM AR-TOOL-12.
- Natural grassland and shrubland vegetation carbon — BLUE bookkeeping model (Hansis et al., 2015). https://doi.org/10.1002/2014GB004997
- Pasture vegetation carbon — 2006 IPCC Guidelines, Vol 4, Ch 6, Table 6.4 (total non-woody biomass, Tier 1), as in Orbae's v2.3 methodology. https://app.orbae.adastra.eco/methodology
- Yield unit conversion — USDA Agricultural Handbook 697, table 6 (marketing bushel weights).
- Milk allocation — IDF (2022), The IDF global Carbon Footprint standard for the dairy sector, Bulletin of the IDF No. 520/2022, International Dairy Federation, Brussels; section 5.4.2 and appendix 10.5.
- MapSPAM's crops as FAOSTAT items — Yu, Q. et al. (2020), A cultivated planet in 2010 – Part 2: The global gridded agricultural-production maps, Earth System Science Data 12, 3545–3572; supplement Table S3. https://doi.org/10.5194/essd-12-3545-2020
- Livestock units — FAO (2011), Guidelines for the preparation of livestock sector reviews, Animal Production and Health Guidelines No. 5, after Chilonda & Otte (2006); the regional table is reprinted as Table 1 of FAOSTAT's Livestock Patterns methodological note. https://www.fao.org/docrep/014/i2294e/i2294e00.pdf, https://files-faostat.fao.org/production/EK/EK_e.pdf, https://www.lrrd.org/lrrd18/8/chil18117.htm
