# Synthetic RS Khatian Land Record Secondary Benchmark (15 Pages)

- **Dataset Type:** Programmatic Synthetic Land Records (Secondary Evaluation)
- **Format:** Department of Land Records and Surveys (DLRS) 8-column RS Khatian format
- **Generation Seed:** 12345
- **Fraction System:** Authentic Bengali base-16 fraction glyphs (আনা, গণ্ডা, কড়া, ক্রান্তি)
- **PII Mitigation:** All owner names replaced with synthetic alphanumeric identifiers (`OWNER_XX_YY`)
- **Total Pages:** 15 high-resolution PNG pages
- **Ground Truth:** Exact cell matrices, table trees, and fraction decompositions recorded in `ground_truth.json`

---

## Column Specification (8 Columns)
1. `খতিয়ান নং` (Khatian No.)
2. `দাগ নং` (Dag No.)
3. `মালিকের নাম ও অংশীদার` (Owner Synthetic ID)
4. `অংশ / হিস্যা` (Ana-Ganda-Kora-Kranti fraction glyphs)
5. `জমির শ্রেণী` (Land Class: নাল, ভিটি, ধানী, বাগান, পুকুর, etc.)
6. `বার্ষিক খাজনা` (Annual Rent)
7. `মন্তব্য` (Remarks: দখলীয়, রেকর্ডীয়, ইত্যাদি)
8. `দস্তখত` (Signature placeholder)

---

## Manifest (SHA-256)

| Page ID | File Name | Rows | Multi-Component Fraction Sample | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
| `khatian_synthetic_01` | `khatian_synthetic_01.png` | 7 | `৪ আনা ০ গণ্ডা` | `53eeb29590ade038971a42ed474362121054f7781125fdd525baf9bca374730d` |
| `khatian_synthetic_02` | `khatian_synthetic_02.png` | 7 | `৩ আনা ২ গণ্ডা ১ কড়া` | `7ee2011c5481ddcea0d68b4066a9163229b569193998daa8b3460d8a7ea382d7` |
| `khatian_synthetic_03` | `khatian_synthetic_03.png` | 7 | `৫ আনা ৪ গণ্ডা` | `fbe6715fb16604428d27fc0735041c46eec6e07ab918798d90933dbbee2041f2` |
| `khatian_synthetic_04` | `khatian_synthetic_04.png` | 6 | `৫ আনা ৪ গণ্ডা` | `785c41a2bda7526bec58732804cfacef7cd7bbf333a45cf2b965e517c6829559` |
| `khatian_synthetic_05` | `khatian_synthetic_05.png` | 7 | `৬ আনা ৮ গণ্ডা ২ কড়া` | `23123c18f43f07f688dac42ad0727daa09e59ca01b74dad55b3cae660339f72f` |
| `khatian_synthetic_06` | `khatian_synthetic_06.png` | 8 | `৩ আনা ২ গণ্ডা ১ কড়া` | `12f847b73d395be634ade07c6f8fff0018a9cafe2d9ba87625ff0edbfe5fedb7` |
| `khatian_synthetic_07` | `khatian_synthetic_07.png` | 6 | `৭ আনা ০ গণ্ডা ১ কড়া` | `94c7cb849c49dded9cf8f18b4832a902b4cc2809f2679065463c9c89922d49aa` |
| `khatian_synthetic_08` | `khatian_synthetic_08.png` | 8 | `১৬ আনা ০ গণ্ডা` | `09b5d228d09e288cce62920d1f2973861477746c5bed48a43f8f65528ca7b5e5` |
| `khatian_synthetic_09` | `khatian_synthetic_09.png` | 8 | `৬ আনা ৮ গণ্ডা ২ কড়া` | `dafaa6597d59d86fc11cefbcb4ff69a7a2b501fc439a488fa8121df299524010` |
| `khatian_synthetic_10` | `khatian_synthetic_10.png` | 6 | `৮ আনা ০ গণ্ডা` | `daf4a8835ed0c19edec96c4b419cfe0fcb52cb893430af92e5887655a9dc9e84` |
| `khatian_synthetic_11` | `khatian_synthetic_11.png` | 8 | `৪ আনা ০ গণ্ডা` | `1b72a08e45870263936d84f2068c29b202fb3cd6b77177fb28326b0c947b3faa` |
| `khatian_synthetic_12` | `khatian_synthetic_12.png` | 8 | `২ আনা ৫ গণ্ডা ০ কড়া ১ ক্রান্তি` | `31473493a2e777dd9498f559b68535500b60147df4cf9b9e3f7a2c61afdae2db` |
| `khatian_synthetic_13` | `khatian_synthetic_13.png` | 7 | `৩ আনা ২ গণ্ডা ১ কড়া` | `e0a755c01e14327841e135a6a4c4bfa3880b66e5bc784533e5de822101154536` |
| `khatian_synthetic_14` | `khatian_synthetic_14.png` | 7 | `১ আনা ১২ গণ্ডা ৩ কড়া` | `d2250cdec19e2faf31d54ce361344793f7c1c3d3793ada279d24ac956cae88b0` |
| `khatian_synthetic_15` | `khatian_synthetic_15.png` | 8 | `৩ আনা ২ গণ্ডা ১ কড়া` | `c2a3c58200c58e6bce1bf51ae7d80f794ee3e10e832428ef1a4a91742ed331c9` |
