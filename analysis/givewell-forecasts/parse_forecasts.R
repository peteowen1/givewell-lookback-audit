# Extract every "Internal forecasts" table from GiveWell's grant pages.
#
# Input: data-raw/givewell-grants/html/*.html, one raw page per grant, downloaded 28 Oct 2026 from the
#        URLs in GiveWell's sitemap (data-raw/givewell-grants/urls.txt).
# Output: analysis/givewell-forecasts/output/forecasts.csv, one row per forecast, with every column the
#         table has (confidence, prediction, deadline, resolution if present) plus page title and URL.
suppressPackageStartupMessages({ library(rvest); library(xml2) })

files <- list.files("data-raw/givewell-grants/html", pattern = "\\.html$", full.names = TRUE)
cat(sprintf("%d grant pages on disk\n", length(files)))

parse_page <- function(f) {
  doc <- tryCatch(read_html(f), error = function(e) NULL)
  if (is.null(doc)) return(NULL)
  title <- html_text2(html_element(doc, "title"))
  h <- html_element(doc, xpath = "//*[@id='Internal_forecasts' or @id='Internal_Forecasts' or contains(translate(normalize-space(.), 'IF', 'if'), 'internal forecasts')][self::h2 or self::h3]")
  if (inherits(h, "xml_missing")) return(data.frame(file = basename(f), title = title, has_forecasts = FALSE))
  tbl <- html_element(h, xpath = "following::table[1]")
  if (inherits(tbl, "xml_missing")) return(data.frame(file = basename(f), title = title, has_forecasts = FALSE))
  rows <- html_elements(tbl, "tr")
  cells <- lapply(rows, function(r) trimws(html_text2(html_elements(r, "th, td"))))
  cells <- cells[lengths(cells) > 0]
  hdr <- tolower(cells[[1]]); body <- cells[-1]
  if (!length(body)) return(data.frame(file = basename(f), title = title, has_forecasts = FALSE))
  get <- function(row, name) { k <- grep(name, hdr); if (length(k) && k[1] <= length(row)) row[k[1]] else NA_character_ }
  data.frame(file = basename(f), title = title, has_forecasts = TRUE,
             confidence = sapply(body, get, "confid|probab|%"),
             prediction = sapply(body, get, "predict|forecast|outcome"),
             by_time = sapply(body, get, "time|date|by"),
             resolution = sapply(body, get, "resol"),
             n_cols = length(hdr), header = paste(hdr, collapse = " | "))
}

all <- do.call(rbind, lapply(files, function(f) { x <- parse_page(f); if (is.null(x)) return(NULL)
  for (k in c("confidence", "prediction", "by_time", "resolution", "n_cols", "header")) if (!k %in% names(x)) x[[k]] <- NA
  x }))
fc <- all[all$has_forecasts, ]
fc$p <- suppressWarnings(as.numeric(sub("%.*$", "", gsub("[^0-9.%]", "", fc$confidence)))) / 100
cat(sprintf("Pages with a forecast table: %d of %d; forecasts: %d; parsed probabilities: %d\n",
            length(unique(fc$file)), length(unique(all$file)), nrow(fc), sum(!is.na(fc$p))))
cat("Header variants:\n"); print(sort(table(fc$header[!duplicated(fc$file)]), decreasing = TRUE))
res <- trimws(fc$resolution); filled <- !is.na(res) & !res %in% c("", "-", "–", "—")
cat(sprintf("Forecasts with a resolution filled in: %d\n", sum(filled)))
dir.create("analysis/givewell-forecasts/output", recursive = TRUE, showWarnings = FALSE)
write.csv(fc, "analysis/givewell-forecasts/output/forecasts.csv", row.names = FALSE)
