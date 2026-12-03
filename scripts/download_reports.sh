#!/bin/bash
# EGX Report Analyst — Phase 0 download script
# Run from the project root:  bash scripts/download_reports.sh
# Creates ~/egx-report-analyst/data/raw/<TICKER>/... and data/download_log.csv

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
LOG="$ROOT/data/download_log.csv"
mkdir -p "$RAW"
echo "ticker,year,doc_type,status,bytes,is_pdf,pages,file,url" > "$LOG"

UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"

# ticker | year | doc_type | url
read -r -d '' LIST <<'EOF'
COMI|2023|annual_report|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2023/cib---ar-2023---final.pdf
COMI|2024|annual_report|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2024/cib-ar-2024-final.pdf
COMI|2025|annual_report|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/annual-reports/2025/cib-ar25----final.pdf
COMI|2023|presentation|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/ir-and-esg-presentations/2023/ir-ppt-4q23.pdf
COMI|2024|presentation|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/ir-and-esg-presentations/2024/ir-ppt---4q24.pdf
COMI|2025|presentation|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/ir-and-esg-presentations/2025/fy25-ir-ppt-final.pdf
COMI|2024|earnings_release|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/earning-releases/2024/4q24-press-release.pdf
COMI|2025|earnings_release|https://www.cibeg.com/-/media/project/downloads/investor-relations/ir-library/earning-releases/2025/4q25-press-release.pdf
HRHO|2023|annual_report|https://efghldg.com/uploads/EFG_Holding_Annual_Report_2023_55d62dd5f6.pdf
HRHO|2024|annual_report|https://efgholding.com/uploads/EFG_AR_2024_The_Growth_Grid_892969f590.pdf
HRHO|2025|annual_report|https://efgholding.com/uploads/EFG_Holding_Annual_Report_2025_25_June_2026_b0f4dfba38.pdf
HRHO|2023|earnings_release|https://efgholding.com/uploads/EFG_Holding_FY_2023_Earnings_Release_bb0c82ef45.pdf
HRHO|2024|earnings_release|https://efgholding.com/uploads/EFG_Holding_FY_24_Earnings_Release_c97fe02b54.pdf
HRHO|2025|earnings_release|https://efgholding.com/uploads/EFG_Holding_FY_2025_Earnings_Release_86c37e7408.pdf
HRHO|2025|financial_statements|https://efgholding.com/uploads/EFG_Holding_Consolidated_Financial_Statements_FY_2025_aacd00f798.pdf
ORAS|2023|annual_report|https://orascom.com/wp-content/uploads/OC-AR-2023.pdf
ORAS|2024|annual_report|https://orascom.com/wp-content/uploads/2024-Annual-Report-OC.pdf
ORAS|2025|annual_report|https://orascom.com/wp-content/uploads/2025-OC-Integrated-Annual-Report.pdf
ORAS|2023|earnings_release|https://orascom.com/wp-content/uploads/FY-2023-Results-Press-Release.pdf
ORAS|2024|earnings_release|https://orascom.com/wp-content/uploads/FY-2024-Results-Press-Release.pdf
ORAS|2025|earnings_release|https://orascom.com/wp-content/uploads/FY-2025-Results-Press-Release.pdf
MASR|2023|annual_report|https://ir.madinetmasr.com/annual-reports/2023/documents/Madinet-Masr-AR23.pdf
MASR|2024|annual_report|https://ir.madinetmasr.com/annual-reports/2024/documents/Madinet-Masr-AR24-vf-2.pdf.pdf
MASR|2025|annual_report|https://irfiles.technologyverse.com/MASR/MMHD-AR2025-vff-compressed.pdf
MASR|2024|earnings_release|https://s3.amazonaws.com/resources.inktankir.com/MASR/Madinet-Masr-ER-FY24-E-vf.pdf
GBCO|2024|annual_report|https://ir.gb-corporation.com/media/annual_reports/files/GB_Annual_Report_2024_znsyYkd.pdf
GBCO|2025|annual_report|https://ir.gb-corporation.com/media/annual_reports/files/GB_Corp_Annual_Report_2025.pdf
FAIT|2023|annual_report|https://www.faisalbank.com.eg/FIB/English/E2023.pdf
FAIT|2024|annual_report|https://www.faisalbank.com.eg/-/media/Files/Reports/e2024.ashx
FAIT|2025|annual_report|https://www.faisalbank.com.eg/-/media/Files/Reports/annual_report2025_en.ashx
EFIH|2025|annual_report|https://irfiles.technologyverse.com/ef/final-report-2025-3.pdf
EFIH|2023|earnings_release|https://irfiles.technologyverse.com/ef/e-finance-FY23-ER-E-Final.pdf
EFIH|2024|earnings_release|https://irfiles.technologyverse.com/ef/e-finance-FY24-ER-Final.pdf
EFIH|2025|earnings_release|https://irfiles.technologyverse.com/ef/e-finance-4Q25-ER-Final.pdf
EFIH|2023|presentation|https://irfiles.technologyverse.com/ef/E-Finance-Earnings-Presentation-FY2023-Final.pdf
EFIH|2024|presentation|https://irfiles.technologyverse.com/ef/E-Finance-Earnings-Presentation-FY2024-Final.pdf
EFIH|2025|presentation|https://irfiles.technologyverse.com/ef/E-Finance-Earnings-Presentation-4Q2025-Final.pdf
EFIH|2023|financial_statements|https://irfiles.technologyverse.com/ef/EFI-2023-12-31-CON-ENG.pdf
EFIH|2024|financial_statements|https://irfiles.technologyverse.com/ef/Consolidated-English-FS-31-Dec-2024.pdf
EFIH|2025|financial_statements|https://irfiles.technologyverse.com/ef/Signed-Consolidated-FS-YE-25-English.pdf
ETEL|2023|earnings_release|https://ir.te.eg/IRMedia/Financial_Information/Earnings_Release/2024/Earnings_Releasea34dfc8e-1eb4-47c6-bf58-23b609c2f542.pdf
ETEL|2024|presentation|https://ir.te.eg/IRMedia/Financial_Information/Results_Presentation/2025/Results_Presentation3740e595-414f-4354-a28b-bca1eece79a4.pdf
ETEL|2025|earnings_release|https://ir.te.eg/IRMedia/Financial_Information/Earnings_Release/2026/Earnings_Releasedf2a8cae-5863-43e4-ba1d-b9e575f4deaa.pdf
ETEL|2025|presentation|https://ir.te.eg/IRMedia/Financial_Information/Results_Presentation/2026/Results_Presentation3f8d131a-eaa2-4454-b8ef-93e030a41e37.pdf
ISPH|2023|earnings_release|https://new.ibnsina-pharma.com/wp-content/uploads/2024/07/Q4-2023.pdf
ISPH|2023|presentation|https://ibnsina-pharma.com/wp-content/uploads/2024/07/Investors-Presentation-FY-2023-.pdf
ISPH|2024|earnings_release|https://ibnsina-pharma.com/wp-content/uploads/2026/05/Ibnsina-Pharma-FY24-Earnings-Release.pdf
ISPH|2024|presentation|https://ibnsina-pharma.com/wp-content/uploads/2026/05/Ibnsina-Pharma-Investor-Presentation-FY2024.pdf
ISPH|2025|earnings_release|https://ibnsina-pharma.com/wp-content/uploads/2026/05/Ibnsina-Pharma-4Q25-Earnings-Release.pdf
ISPH|2025|presentation|https://ibnsina-pharma.com/wp-content/uploads/2026/05/Ibnsina-Pharma-Investor-Presentation-FY2025.pdf
ISPH|2025|financial_statements|https://ibnsina-pharma.com/wp-content/uploads/2026/04/IbnSina-Pharma-Q4-Dec-25-Consolidated-En-FSs-Issued.pdf
JUFO|2023|annual_report|https://juhayna.com/app/uploads/2024/06/1718272021_124_6125308_jufoar23v10.4final1.pdf
JUFO|2024|annual_report|https://www.juhayna.com/app/uploads/2025/06/1749998054_758_24152833_jufoar24englishfinal.pdf
JUFO|2024|earnings_release|https://juhayna.com/app/uploads/2025/03/1742945270_652_729111_fy24earningreleaseenglish.pdf
TMGH|2023|earnings_release|https://talaatmoustafa.com/upload/TMG%20Holding%204Q23%20earnings%20release.pdf
TMGH|2024|earnings_release|https://talaatmoustafa.com/upload/TMG%20Holding%20FY24%20earnings%20release%20vFINAL.pdf
TMGH|2023|presentation|https://talaatmoustafa.com/upload/TMGH%20IR%20Presentation%20FY2023.pdf
TMGH|2023|financial_statements|https://talaatmoustafa.com/upload/TMG%20Consolidated%20FS%2031%20Dec.%202023.pdf
TMGH|2025|financial_statements|https://talaatmoustafa.com/upload/Consolidated%20financial%20statements%20for%20the%20year%20ended%2031-12-2025-English.pdf
CIEB|2023|earnings_release|https://www.ca-egypt.com/wp-content/uploads/2024/02/CAE-Q4-2023-English_Press_Release.pdf
CIEB|2024|earnings_release|https://ca-egypt.com/app/uploads/2025/02/CAE_Press_Release_Q4-2024_English.pdf
CIEB|2025|earnings_release|https://www.ca-egypt.com/app/uploads/2026/02/CAE-Press-Release-Q4-2025-English.pdf
CIEB|2023|presentation|https://ca-egypt.com/app/uploads/2024/08/Investors-relations-December-2023.pdf
CIEB|2024|presentation|https://www.ca-egypt.com/app/uploads/2025/05/Investors-Presentation-2024.pdf
CIEB|2025|presentation|https://www.ca-egypt.com/app/uploads/2026/03/Investor-Conference-Q4-2025-publish-version.pdf
CIEB|2023|financial_statements|https://www.ca-egypt.com/app/uploads/2024/03/Consolidated_Financial_Statements_31_Dec_2023-English-.pdf
CIEB|2024|financial_statements|https://www.ca-egypt.com/app/uploads/2025/02/Consolidated_Financial_Statements_31_December_2024_English.pdf
CIEB|2025|financial_statements|https://www.ca-egypt.com/app/uploads/2026/03/4-Consolidated-Financial-Statements-31-December-2025-English.pdf
CIEB|2023|integrated_report|https://www.ca-egypt.com/app/uploads/2024/11/Credit-Agricole-Integrated-Report-2023-3.pdf
CIEB|2024|integrated_report|https://www.ca-egypt.com/app/uploads/2025/09/Credit-Agricole-Integrated-Report-2024.pdf
EOF

total=0; ok=0
while IFS='|' read -r ticker year dtype url; do
  [ -z "$ticker" ] && continue
  total=$((total+1))
  mkdir -p "$RAW/$ticker"
  out="$RAW/$ticker/${year}_${dtype}.pdf"
  printf "[%2d] %-5s %s %-21s ... " "$total" "$ticker" "$year" "$dtype"
  code=$(curl -sSL --fail --retry 2 --max-time 120 -A "$UA" -o "$out" -w "%{http_code}" "$url" 2>/dev/null)
  bytes=$( [ -f "$out" ] && wc -c < "$out" | tr -d ' ' || echo 0 )
  is_pdf=no
  [ -f "$out" ] && head -c 4 "$out" | grep -q "%PDF" && is_pdf=yes
  pages=""
  if [ "$is_pdf" = yes ]; then
    pages=$(mdls -raw -name kMDItemNumberOfPages "$out" 2>/dev/null | grep -E '^[0-9]+$')
    ok=$((ok+1)); echo "OK ($((bytes/1024)) KB)"
  else
    echo "FAILED (http $code)"; rm -f "$out"; out=""
  fi
  echo "$ticker,$year,$dtype,$code,$bytes,$is_pdf,$pages,\"$out\",\"$url\"" >> "$LOG"
done <<< "$LIST"

echo
echo "Done: $ok / $total files downloaded."
echo "Folder: $ROOT"
echo "Log:    $LOG"
