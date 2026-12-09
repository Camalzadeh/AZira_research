# Pest Qovluqlarının Tərkibi və Faylların İzahı

GBIF (Global Biodiversity Information Facility) platformasından yüklənən hər bir pest qovluğunun (məsələn: `Helicoverpa armigera`, `Tuta absoluta` və s.) içində xüsusi formatda (Darwin Core Archive) məlumatlar olur. 

Aşağıda bu faylların hər birinin nə işə yaradığı və sənin onlardan necə istifadə edə biləcəyin barədə detallı məlumat verilib:

---

### 1. `occurrence.txt` (Ən vacib mətn faylı)
q1wBu fayl datasetin onurğa sütunudur. Burada həmin pestin dünyada harda, nə vaxt və kim tərəfindən tapıldığına/müşahidə edildiyinə dair **standartlaşdırılmış** məlumatlar var.

**İstifadə edə biləcəyin əsas sütunlar:**
- **`gbifID`**: Hər bir qeydin unikal nömrəsi. Bu nömrə vasitəsilə şəkli (multimedia.txt) və məkanı (occurrence.txt) bir-biri ilə əlaqələndirə bilərsən.
- **`decimalLatitude` və `decimalLongitude`**: Pestin görüldüyü yerin dəqiq GPS koordinatları. Xəritədə göstərmək üçün idealdır.
- **`eventDate` / `year` / `month`**: Pestin hansı tarixdə, ilin hansı ayında müşahidə edildiyi. Mövsümi aktivliyi (pestin hansı aylarda daha çox yayıldığını) analiz etmək üçün çox yararlıdır.
- **`country` / `stateProvince`**: Ölkə və region adları.
- **`basisOfRecord`**: Məlumatın mənbəyi (məsələn, `HumanObservation` - insan tərəfindən görülüb, `PreservedSpecimen` - laboratoriya/herbari nümunəsidir).

### 2. `multimedia.txt` (Şəkillərin mənbəyi)
Bizim şəkil yükləmək üçün istifadə etdiyimiz əsas fayl budur. Burada canlının şəkilləri, bəzən isə səs və ya video qeydləri olur.

**İstifadə edə biləcəyin əsas sütunlar:**
- **`gbifID`**: `occurrence.txt` ilə əlaqə qurmaq üçün. Yəni bu şəkil hansı koordinatda çəkilib bilmək üçün.
- **`identifier`**: Şəklin birbaşa HTTP/HTTPS URL adresi.
- **`format`**: Faylın tipi (məsələn, `image/jpeg`).
- **`license`**: Şəklin müəllif hüquqları (məsələn, sərbəst istifadə üçün CC0 və ya CC-BY).

### 3. `verbatim.txt`
Bu fayl strukturca `occurrence.txt`-yə çox bənzəyir. Fərqi odur ki, burada məlumatlar GBIF tərəfindən "təmizlənmədən" və "standartlaşdırılmadan" əvvəlki orijinal (xam) formadadır. Məsələn, tarixi kimsə "12th of May 2020" yazıbsa, burada eləcə qalır, amma `occurrence.txt`-də bu `2020-05-12` kimi düzəldilir. Çox vaxt buna ehtiyac qalmır.

### 4. `metadata.xml` və `meta.xml`
Datasetin texniki pasportlarıdır. 
- **`metadata.xml`**: Bu məlumatların kimlər tərəfindən yığıldığı, hansı layihələr çərçivəsində edildiyi, abstrakt və əlaqə məlumatlarını ehtiva edir.
- **`meta.xml`**: Proqramların (məsələn, Python-un) bu mətn fayllarını (txt) düzgün oxuması üçün təlimatdır (sütunların hansı tipdə olması, hansı simvolla ayrılması və s.).

### 5. `citations.txt` və `rights.txt`
- **`citations.txt`**: Əgər bu datadan istifadə edib elmi məqalə və ya rəsmi proqram yazırsansa, məlumatı verən qurumlara (məsələn, muzeylərə, universitetlərə) necə istinad (referans) etməli olduğunu göstərir.
- **`rights.txt`**: Müəllif hüquqları barədə ümumi hüquqi xəbərdarlıqlar.

---

### Sən bu məlumatlardan tətbiqində necə istifadə edə bilərsən? (İdeyalar)
1. **Xəritə (Heatmap)**: `occurrence.txt`-dəki GPS koordinatlarını oxuyaraq tətbiqində "Bu zərərverici ən çox hansı regionlarda yayılıb?" deyə istilik xəritəsi (heatmap) qura bilərsən.
2. **Mövsüm Xəbərdarlığı**: `eventDate` məlumatlarını analiz edərək, fermerlərə tətbiq daxilində bildiriş göndərə bilərsən: *"Diqqət! İyun ayındayıq, Helicoverpa armigera bu ayda ən çox yayılmış pestdir!"*
3. **Məlumat Baza (Encyclopedia)**: Tətbiqində hər pest üçün "Məlumat" bölməsi açaraq, bu fayllardakı ölkə və yayılma statistikalarını fermerlərə göstərə bilərsən.
