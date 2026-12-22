# E7: CPMBench JSON kaydi <-> ETSI TS 103 324 v2.1.1 (ASN.1 UPER) alan eslemesi

Amac: hakemlerin "JSON kayitlariniz CPM standardina uyuyor mu" sorusuna olculebilir yanit. Katman
`scripts/asn1_cpm.py`; `scripts/cpm_encoder.py`dan bagimsizdir. Resmi moduller: `third_party/etsi_asn1/`
(kaynak ve surum: `third_party/etsi_asn1/KAYNAK.md`; CPM etiket v2.1.1, CDD commit 55ae879).
Yontem: kayit -> `CollectivePerceptionMessage` degeri -> UPER (asn1tools 0.169) -> coz -> fiziksel birim.

**Ozet bulgu (durust).** Kayit, **kayiplı ve kismen sentetik** bir bicimde gecerli bir CPM v2.1.1 UPER
mesajina cevrilebiliyor (41.080/41.080 kayit kodlandi, hepsi ASN.1 duzeyinde birebir gidis-donus). Ama bu
"JSON'umuz standarda uyuyor" demek DEGIL: (i) gonderen hizi/ivmesi/boyutu CPM'de yoktur ve atlanir,
(ii) 3 zorunlu alan sentetiktir, (iii) tum guven/dogruluk alanlari `unavailable`dir, (iv) nesne konum/hizi ASN.1 tarafinda standardin
tarif ettigi ENU cercevesine DONDURULUR (madde F2); gonderen yonu CAM'den alinir (CAM+CPM alici varsayimi). `cpm_encoder.py` ciktisi ham halde standarda uymaz; uyum yalniz bu
esleme katmani uzerinden, belgelenen kayiplarla iddia edilebilir.

## 1. Alan esleme tablosu

Kisaltma: ASN yolu `CollectivePerceptionMessage` kokunden; tip adi parantez icinde. "sent." = kayitta
karsiligi olmayan, zorunlu oldugu icin SENTETIK uretilen deger.

| JSON alani | ASN.1 yolu (tip) | Birim / olcek | Aralik (kodlanabilir) | Not |
|---|---|---|---|---|
| `protocolVersion` | `header.protocolVersion` (OrdinalNumber1B) | 1 | sabit 2 (tip kisitli) | Kayittaki deger kullanilmaz, 2 sabit |
| `messageID` | `header.messageId` (MessageId) | `cpm`=14 | sabit 14 | |
| `stationID` | `header.stationId` (StationId) | 1 | 0..4294967295 | Aralik disi: kodlanamaz (hata, sayilir) |
| `managementContainer.stationID` | - | - | - | Eslenemez: baslikta kopya |
| `generationDeltaTime` (+ `managementContainer.` kopyasi) | - | - | - | **Eslenemez**: v2'de yok. `referenceTime mod 65536` olarak geri uretilebilir (sent. tabanla, asagida) |
| `timestep` | `payload.managementContainer.referenceTime` (TimestampIts) | ms, 2004-01-01'den | 0..4398046511103 | **SENTETIK**: taban 2026-01-01 (artik saniye yok sayildi), 65536 ms katina yuvarlandi, `+ timestep*100 ms`. Gercek mesaj saatini temsil etmez |
| `managementContainer.referencePosition.latitude` | `...referencePosition.latitude` (Latitude) | 1e-7 derece | -9e8..9e8 (900000001 = unavailable) | Niceleme: yari-LSB 5e-8 derece (~5.6 mm) |
| `...longitude` | `...referencePosition.longitude` (Longitude) | 1e-7 derece | -1.8e9+1..1.8e9 | -1.8e9 kullanilmaz (valueNotUsed) |
| `...altitude` | `...referencePosition.altitude.altitudeValue` (AltitudeValue) | 0.01 m | -100000..800000 (800001 = unavailable) | Yari-LSB 5 mm |
| (yok) | `...referencePosition.positionConfidenceEllipse` (PosConfidenceEllipse) | - | - | `unavailable` (4095/4095/3601): kayitta konum hatasi bilgisi yok |
| (yok) | `...altitude.altitudeConfidence` (AltitudeConfidence) | - | - | `unavailable` |
| (yok) | `...segmentationInfo`, `messageRateRange` | - | - | OPTIONAL, yok |
| `stationDataContainer.vehicleData.heading` | `cpmContainers[id=1].orientationAngle.value` (OriginatingVehicleContainer / Wgs84Angle) | 0.1 derece, kuzeyden saat yonu | 0..3599 (3600 kullanilmaz, 3601 unavailable) | 359.95-360 -> 0'a sarilir. Yari-LSB 0.05 derece. Nesne donusunde kullanilan yon budur (nicelenmis deger) |
| (yok) | `...orientationAngle.confidence` (Wgs84AngleConfidence) | - | - | `unavailable` (127) |
| `stationDataContainer.vehicleData.speed` | - | - | - | **ESLENEMEZ** (F1) |
| `stationDataContainer.vehicleData.acceleration` | - | - | - | **ESLENEMEZ** (F1) |
| `stationDataContainer.vehicleData.length/width/height` | - | - | - | **ESLENEMEZ** (F1) |
| `sensors[]` | `cpmContainers[id=3]` (SensorInformationContainer, SIZE 1..128) | | | Sensor yoksa konteyner eklenmez |
| `sensors[].sensorID` | `.sensorId` (Identifier1B) | 1 | 0..255 | |
| `sensors[].sensorType` | `.sensorType` (SensorType) | lidar->2 (`lidar`), camera->3 (`monovideo`), radar->1 (`radar`) | | Adlandirma esdeger kabul edildi |
| `sensors[].range_m` | `.perceptionRegionShape` = `circular.radius` (Shape / CircularShape / StandardLength12b) | 0.1 m | 0..4095 (409.5 m) | **Varsayim**: algilama bolgesi daire. Gercek kamera/radar FOV'u daire degil; kayitta aci bilgisi yok |
| (yok) | `.perceptionRegionConfidence` | - | - | OPTIONAL, yok |
| (yok) | `.shadowingApplies` (BOOLEAN) | - | - | **SENTETIK** zorunlu: `true` (TS 103 324 v2.1.1 md. 7.1.6, s. 26: algi guveni golgede kalan bolgede gecerli degilse true; LiDAR ortulmeye tabi). 16 Ara 2026'ya kadar yanlislikla `false` idi; 1 bitlik alan, ileti boyu ve gidis-donus sonucu degismez |
| `perceivedObjects[]` | `cpmContainers[id=5].perceivedObjects` (PerceivedObjectContainer / PerceivedObjects, SIZE 0..255) | | | |
| `numberOfPerceivedObjects` | `.numberOfPerceivedObjects` (CardinalNumber1B) | 1 | 0..255 | Kayittaki iddia aynen yazilir; `len`'den farkliysa `notes`ta sayilir |
| `objectID` | `.objectId` (Identifier2B) | 1 | 0..65535 | Disinda: kodlanamaz (hata, sayilir; kirpilmaz) |
| `xDistance`, `yDistance`, `zDistance` | `.position.{x,y,z}Coordinate.value` (CartesianPosition3dWithConfidence / CartesianCoordinateWithConfidence / CartesianCoordinateLarge) | 0.01 m | -131071..131070 (+-1310.7 m); -131072 / 131071 = outOfRange | **Ego -> ENU dondurulur** (x=Dogu, y=Kuzey), oteleme yok; yatay yari-LSB 5 mm, ego'ya geri donuste <= 5*sqrt(2) = 7.07 mm. z degismez. Bkz. F2 |
| (yok) | `.position.*.confidence` (CoordinateConfidence) | - | - | `unavailable` (4096) |
| `xSpeed`, `ySpeed` | `.velocity` = `cartesianVelocity.{x,y}Velocity.value` (Velocity3dWithConfidence / VelocityCartesian / VelocityComponentValue) | 0.01 m/s | -16382..16381 (+-163.8 m/s); -16383 / 16382 outOfRange, 16383 unavailable | Ayni ego -> ENU donusu. z-hizi yok (OPTIONAL, atlandi) |
| (yok) | `.velocity...confidence` (SpeedConfidence) | - | - | `unavailable` (127) |
| `detectionConfidence` | `.objectPerceptionQuality` (ObjectPerceptionQuality) | 15 * c | 0..15 | **Kaba niceleme**: yari-LSB 1/30 = 0.033. Anlam kaymasi: kayit "tespit guveni", ASN "genel algi kalitesi" (0 = hayalet/guven yok). Sinif guveni (`classification.confidence`) AYRI ve `unavailable` (101) |
| `objectClassification` | `.classification[0].objectClass` (ObjectClassDescription / ObjectClass) | | | `vehicle` -> `vehicleSubClass: unknown(0)` (alt sinif yok); `pedestrian` -> `vruSubClass: pedestrian: unavailable`; `bicycle` -> `vruSubClass: bicyclistAndLightVruVehicle: bicyclist`; `unknown` -> `otherSubClass: unknown(0)` |
| (yok) | `.measurementDeltaTime` (DeltaTimeMilliSecondSigned) | ms | -2048..2047 | **SENTETIK** zorunlu: 0 (kayitta nesne basina olcum zamani ofseti yok) |
| (yok) | `.objectAge` | ms | 0..2047 | OPTIONAL (gorev metninin aksine zorunlu degil); atlandi |
| (yok) | `.velocity z`, `.acceleration`, `.angles`, `.zAngularVelocity`, `.objectDimensionX/Y/Z`, `.sensorIdList`, `.mapPosition`, `.lowerTriangularCorrelationMatrices` | | | OPTIONAL, kayitta yok, atlandi. Nesne boyutu ve ivmesi kayitta olmadigindan dogal olarak yok |
| `scenarioID` | - | - | - | Benchmark meta verisi, mesaj icerigi degil |
| `label`, `groundTruthID`, `isMalicious`, `attackType`, `trueStationID` | - | - | - | Yayimlanan kayitta zaten yok (`.ann.jsonl`), CPM'e girmez |

Not (CpmContainers, ASN.1 sinifi/open type): `containerData` once kendi tipiyle kodlanip bayt olarak gomulur;
bu yuzden her konteyner UPER'de uzunluk onekli (tam oktet) olur. Boyut sayilari bunu icerir. Ayrica
`ConstraintWrappedCpmContainers` OriginatingVehicle ve OriginatingRsu konteynerinin birlikte bulunmasini yasaklar;
biz yalniz OriginatingVehicle (id 1) kullaniyoruz.

## 2. CPM'de karsiligi olmayan alanlar (ASN.1'den dogrulandi)

`CPM-OriginatingStationContainers.asn`: `OriginatingVehicleContainer ::= SEQUENCE { orientationAngle
Wgs84Angle, pitchAngle OPTIONAL, rollAngle OPTIONAL, trailerDataSet OPTIONAL, ... }`. Baska gonderen alani
yoktur (CPM v1'de de hiz/ivme/boyut CAM'e birakilmisti; v2'de de boyle). Dolayisiyla:

- **F1.** `vehicleData.speed`, `acceleration`, `length`, `width`, `height` -> **kodlamada atlanir**
  (`UNMAPPED`). Gonderenin hizi/ivmesi bir CPM alicisina CPM'den gecmez (CAM'den gelir). Ozellikle E0b'deki
  "isaretli boyuna ivme" ve gonderen-hizina dayanan tutarlilik ozellikleri, bir CPM-yalniz benchmark'ta
  alicinin elinde olmayan bilgiye dayanir. Bu bir tasarim karari: ya CAM ile birlestirilmis alici modeli
  varsayilir (makalede acikca yazilmali) ya da bu ozellikler CPM-yalniz senaryodan cikarilir.
- `generationDeltaTime` v2'de yoktur; `referenceTime` ile degisti.
- Nesne duzeyinde: nesne ivmesi ve boyutu kayitta yok (ASN.1'de OPTIONAL oldugu icin sorun degil).

## 3. Gidis-donus sonuclari

Veri: `WORK/smoke_clean/inj_*/s00000.jsonl` (tum kayitlar, yayimlanan v3 kaydi), her dosya bir
saldiri tipi (ghost_vehicle, coordinated_fdi, replay, sybil, acc[benign]). Komut:
`python scripts/asn1_cpm.py --check <dosya>`.

| Dosya | Kayit | Kodlanan | ASN.1 birebir | UPER bayt ort / medyan / p95 / maks | Aralik disi | unavailable (None) |
|---|---|---|---|---|---|---|
| inj_ghost_vehicle | 7200 | 7200 | 7200 (100%) | 122.1 / 105 / 208 / 260 | 0 | 0 |
| inj_coordinated_fdi | 7200 | 7200 | 7200 (100%) | 114.3 / 105 / 207 / 260 | 0 | 0 |
| inj_replay | 7180 | 7180 | 7180 (100%) | 110.4 / 105 / 183 / 260 | 0 | 0 |
| inj_sybil | 12300 | 12300 | 12300 (100%) | 115.5 / 105 / 183 / 260 | 0 | 0 |
| inj_acc (benign) | 7200 | 7200 | 7200 (100%) | 110.5 / 105 / 183 / 260 | 0 | 0 |
| **Toplam** | **41080** | **41080** | **41080 (100%)** | **ort ~114.7** | **0** | **0** |

Niceleme hatasi ust siniri (gozlenen max; tum dosyalarda ayni; teorik yari-LSB):

| Alan | Gozlenen max | Teorik sinir |
|---|---|---|
| latitude / longitude | 5.0e-8 derece | 5e-8 (~5.6 mm) |
| altitude | 4.997e-3 m | 5e-3 m |
| detectionConfidence | 0.0333 | 1/30 |
| xDistance / yDistance (ego, donme + cm yuvarlama) | 6.8e-3 m / 6.6e-3 m | 5*sqrt(2) = 7.07e-3 m |
| xSpeed / ySpeed (ego) | 6.4e-3 / 6.7e-3 m/s | 7.07e-3 m/s |
| zDistance, heading, sensor menzili | 0 | 5 mm / 0.05 derece / 0.05 m |

Yorum: heading, z ve sensor menzili kayitta zaten ayni cozunurlukte oldugundan sifir kayip. Nesne x/y/hiz
ENU'ya donme + 0.01 birim yuvarlama + geri donmeden gecer; hata sifir degil, <= 7.07 mm (m/s), gozlenen
max 6.8 mm. Enlem/boylam/yukseklik ve guven de gercek niceleme hatasi tasir. Gidis-donus esitligi ASN.1
deger duzeyinde hala %100; UPER boyutu donmeden etkilenmedi. Guven, 16
duzeye (0..15) iner: bu, guven tabanli bir MBD ozelligi icin bilgi kaybidir (ozelligi CPM
duzeyinden turetirsek kayitliyla ayni degildir).

Aralik disi (sessiz kirpma yok): bu 5 dosyada ASN.1 aralik disi deger YOK. Ama veri `perceivedObjects` icinde
`|xDistance|` en fazla 85.39 m (radar 80 m, lidar 50 m); bu ASN.1 sorunu degil, veri/enjektor tutarsizligidir
(E0a bulgusuyla ilgili: nesne sensor menzili disinda). Aralik disi icin kodlayici davranisi:
mesafe/hiz/yukseklik/guven tasarsa ASN.1 `outOfRange` isaretcisine cekilir ve `Stats.clipped`te sayilir;
`objectID`/`stationID`/nesne sayisi icin hata verilir (kodlanamayan kayit olarak sayilir). Ayrica `tests/`te
sinanir.

### 3.1 Ek gidis-donus: T2 ve T3, makalenin ana verisi (2026-12-16)

Ilk 5 dosya T2 (position_falsification) ve T3 (object_pos_falsification) icermiyordu. Kural (sonuca bakmadan,
onceden): her tipin `manifest.csv`teki ilk senaryosu; ana veri `v3_t3fix` ve `v4`. Ayni betik ve olcut:
`python scripts/asn1_cpm.py --check WORK/e1_v3/<veri>/<s>.jsonl` (conda `cpmbench`, `-I`, nice 19; yalniz
okuma, e1_v3'e yazilmadi; ham cikti kayit disi scratchpad'de).

| Veri | Dosya (tip) | Kayit | Kodlanan | ASN.1 birebir | UPER bayt ort / medyan / p95 / maks | Aralik disi | Hata |
|---|---|---|---|---|---|---|---|
| v3_t3fix | s00000 (T2) | 7200 | 7200 | 7200 (100%) | 88.8 / 79 / 156 / 208 | 0 | yok |
| v3_t3fix | s00003 (T3) | 7200 | 7200 | 7200 (100%) | 89.6 / 79 / 156 / 258 | 0 | yok |
| v4 | s00000 (T2) | 7200 | 7200 | 7200 (100%) | 85.3 / 79 / 156 / 208 | 0 | yok |
| v4 | s00003 (T3) | 7200 | 7200 | 7200 (100%) | 89.6 / 79 / 156 / 258 | 0 | yok |

Toplam 28.800 kayit, 28.800 birebir; alan uyusmazligi 0, kodlanamayan 0, unavailable 0, aralik disi 0. Niceleme
hatalari 3. bolumdeki tabloyla ayni sinirlar icinde (en buyuk gozlenen: x/y mesafe 6.9e-3 m, hiz 6.9e-3 m/s,
konum 5.0e-8 derece; teorik 7.07e-3 / 5e-8). Notlar:
- v4 s00003 (T3) `cmp` ile v3_t3fix s00003 ile bayt bayt aynidir (v4 yalniz T2/T5'i degistirdi), yani T3 icin
  bagimsiz ikinci ornek degil; v4 s00000 (T2) v3_t3fix'ten farkli (satir 403'te ayrilir), bayt ortalamasi 88.8 -> 85.3.
- Her tipten tek senaryo: T2/T3 icin kapsam iddiasi "bu 4 dosyada kayipsiz", tum 72'ser senaryo icin degil.
- Uyusmayan kayit cikmadi, bu yuzden gizlenecek/aciklanacak bir sey yok.

## 4. Acik / belirsiz kararlar

- **F2. Eksen cercevesi (karar uygulandi).** Kaynak cumle (`CPM-PerceivedObjectContainer.asn`, `PerceivedObjects`):
  "This DF provides a list of perceived objects represented in the coordinate system in which the y-axis
  corresponds to the North direction, the x-axis to the East direction, and the z- axis to the vertical
  direction." CDD tarafi (`CartesianPosition3dWithConfidence`, `VelocityCartesian`) yalniz "cartesian coordinate
  system" der, cerceve tanimlamaz; baglayici tanim CPM'in bu cumlesidir (arac cercevesi degil, ENU).
  ASN.1 katmani nesne konum ve hizini ego cercevesinden ENU'ya cevirir:
  `X = x cos(yaw) - y sin(yaw)`, `Y = x sin(yaw) + y cos(yaw)`, `yaw = world_frame.ego_yaw(heading)`;
  referans nokta gondericinin kendisi (oteleme yok). `asn1_to_record_fields` ters donusle ego'ya doner;
  JSON veri seti ego cercevesinde kalir. Kullanilan heading, kodlanan 0.1 derece nicelenmis degerdir.
  Heading yoksa kayit kodlanamaz (hata).
  **CAM+CPM alici varsayimi:** CPM'de gonderen yonu `orientationAngle` olarak vardir, ama gonderen hizi/ivmesi/boyu
  yoktur (F1); karar: alici CAM ve CPM'i birlikte alir, hiz/ivme/boyu CAM'den bilir; dondurmede kullanilan
  referans yon kayittaki `heading` alanidir. Standart metninin (PDF) bu cumleyi ayni sekilde baglayici
  kilip kilmadigini dogrulamadim; yalniz ASN.1 yorumundan ve docs/*.md'den okudum.
- Nicelemede yari-LSB yuvarlamasi secildi; ASN.1 aciklamalari "<= n*birim ve > (n-1)*birim" (tavan) der.
  Tavan semantigi ile hata ustu 1 LSB olurdu; yuvarlama literal okumadan sapar.
- Algi kalitesi (`objectPerceptionQuality`) ile `detectionConfidence` birebir ayni kavram degil; sinif guveni
  ayri `unavailable`. Alternatif: `detectionConfidence`'i sinif guvenine (`ConfidenceLevel` 1..100 %, daha ince
  cozunurluk) yazmak; secilmedi.
- `vehicle` icin `vehicleSubClass=unknown(0)`; kayitta arac alt sinifi yok.
- Sensor bolgesi dairesel varsayildi; `shadowingApplies=true` sentetik. Kamera ve radar tespit uretmez, yalniz ilan edilen menzildir; LiDAR 50 m ilan edildigi icin 50-80 m arasi nesneleri kapsayan tek bolge radar kaydidir, bu yuzden kodlamadan cikarilmadi.
- Bu dogrulama sozdizimsel/anlamsal ASN.1 uyumudur; TS 103 324'un uretim kurallari (mesaj uretim tetikleyicileri,
  nesne secim/yineleme kurallari, segmentasyon, guvenlik) kapsam disidir ve dogrulanmadi.
