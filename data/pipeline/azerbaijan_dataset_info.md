# Azerbaijan Dataset Təhlili

Bu sənəd `Azerbaijan` qovluğundakı datasetin məzmunu və strukturu haqqında məlumat verir.

## Ümumi Məlumat
Bu dataset **GBIF (Global Biodiversity Information Facility)** platformasından yüklənmişdir. Əsas filtr olaraq **"PublishingCountry is Azerbaijan"** (Məlumatın Azərbaycan tərəfindən nəşr olunduğu) seçilmişdir.

**Əsas Mənbələr:**
- **eBird Observation Dataset:** ~190,737 qeyd (Quşların müşahidəsi).
- **Herbarium BAK:** ~16,733 qeyd (Azərbaycan Botanika İnstitutunun herbari nümunələri).

---

## Faylların İzahı

### 1. `occurrence.txt` (~200 MB)
Bu, datasetin əsas faylıdır. Burada hər bir canlının (pest, quş, bitki və s.) harda və nə vaxt tapıldığına dair tam məlumatlar var.
- **gbifID:** Hər bir qeyd üçün unikal ID.
- **scientificName:** Canlının elmi adı (məs: `Amberboa glauca`, `Cynanchum acutum`).
- **eventDate:** Tapılma tarixi.
- **decimalLatitude / decimalLongitude:** Koordinatlar (GPS koordinatları).
- **stateProvince:** Tapıldığı rayon və ya ərazi (məs: Quba, Lənkəran, Zaqatala).
- **basisOfRecord:** Məlumatın növü (`PRESERVED_SPECIMEN` - qurudulmuş nümunə, `HUMAN_OBSERVATION` - müşahidə).

### 2. `multimedia.txt`
Bu fayl boşdur və ya yalnız başlıqlardan ibarətdir. Bu o deməkdir ki, bu xüsusi dataset daxilində birbaşa **şəkil URL-ləri yoxdur**. Bu dataset daha çox canlının yayılma arealı və statistikası üçün nəzərdə tutulub.

### 3. `metadata.xml`
Datasetin yaranma tarixi, müəllifləri və lisenziya şərtləri haqqında texniki məlumatları ehtiva edir.

---

## Bu dataset nə üçün istifadə oluna bilər?
1. **Xəritəçəkmə (Mapping):** Azərbaycanın hansı rayonlarında hansı pestlərin və ya bitkilərin daha çox yayıldığını müəyyən etmək üçün.
2. **Mövsümi Analiz:** Pestlərin ilin hansı aylarında daha aktiv olduğunu görmək üçün (`eventDate` sütunu vasitəsilə).
3. **Növ Müxtəlifliyi:** Azərbaycanda qeydiyyata alınmış bütün növlərin siyahısını çıxarmaq üçün.

> [!NOTE]
> Əgər bu datasetdən şəkil yükləmək istəyirsinizsə, təəssüf ki, `multimedia.txt` faylı boş olduğu üçün bu mümkün olmayacaq. Bu qovluqdakı məlumatlar ancaq mətn/statistik analiz üçündür.
