# Chart 01: GiveWell's optimism gap by forecast type, with grant-clustered 95% intervals.
# Input output/hand_tag_gap.csv (from score_hand_tags.py). Output output/01-optimism-by-type.png.
# Palette: dataviz reference slot 1 (#2a78d6) for intervals that clear zero; grey for unresolved.
suppressPackageStartupMessages({ library(ggplot2); library(ragg) })

d <- read.csv("analysis/givewell-forecasts/output/hand_tag_gap.csv")
stopifnot(nrow(d) == 6, d$n[d$group == "All scored"] == 81)
lab <- c("All scored" = "All forecasts", delivery = "Grantee delivers by a date",
         external = "Other organisations act", decision = "GiveWell decides to fund",
         "cost-effectiveness" = "Cost-effectiveness clears a line", result = "Measured programme results")
d$label <- sprintf("%s  (n=%d, %d grants)", lab[d$group], d$n, d$grants)
d$label <- factor(d$label, levels = d$label[order(d$group == "All scored", d$gap_pts, decreasing = c(TRUE, FALSE), method = "radix")])
d$clear <- ifelse(d$lo_pts > 0, "Range clears zero", "Range crosses zero")
ink <- "#0b0b0b"; ink2 <- "#52514e"; surface <- "#fcfcfb"; grid <- "#e6e5e0"

p <- ggplot(d, aes(y = label, colour = clear)) +
  geom_vline(xintercept = 0, colour = ink2, linewidth = 0.6) +
  geom_linerange(aes(xmin = lo_pts, xmax = hi_pts), linewidth = 2.2, lineend = "round") +
  geom_point(aes(x = gap_pts), size = 3.2, shape = 21, fill = surface, stroke = 1.3) +
  geom_text(aes(x = hi_pts, label = sprintf("%+.0f", floor(gap_pts + 0.5))), nudge_x = 2, hjust = 0, size = 3.6, colour = ink) +
  annotate("text", x = 1.5, y = 0.45, label = "too optimistic \u2192", hjust = 0, colour = ink2, size = 3.3) +
  annotate("text", x = -1.5, y = 0.45, label = "\u2190 too pessimistic", hjust = 1, colour = ink2, size = 3.3) +
  scale_colour_manual(values = c("Range clears zero" = "#2a78d6", "Range crosses zero" = "#a3a29c"), name = NULL) +
  scale_x_continuous(limits = c(-40, 68), breaks = seq(-40, 60, 20), labels = function(x) sprintf("%+d", x)) +
  coord_cartesian(clip = "off") +
  labs(title = "GiveWell is over-optimistic about its own decisions and grantee timelines",
       subtitle = "Average stated chance of the good outcome minus how often it happened, percentage points.\nCircle: the gap. Bar: 95% range from resampling whole grants. Above zero means too optimistic.",
       x = NULL, y = NULL,
       caption = "Source: 'Internal forecasts' tables on GiveWell grant pages, downloaded 28 Oct 2026; GiveWell's own Yes/No resolutions.\n81 of 91 resolved forecasts, hand-tagged; 3 inconsistent and 7 neutral rows dropped, bad-news rows flipped.") +
  theme_minimal(base_size = 13, base_family = "sans") +
  theme(plot.background = element_rect(fill = surface, colour = NA),
        panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = grid, linewidth = 0.4),
        axis.text = element_text(colour = ink2), axis.text.y = element_text(colour = ink, size = 11),
        plot.title = element_text(colour = ink, face = "bold", size = 14),
        plot.subtitle = element_text(colour = ink2, size = 10.5, margin = margin(b = 10)),
        plot.caption = element_text(colour = ink2, size = 8.5, hjust = 0),
        legend.position = "top", legend.justification = "left", legend.text = element_text(colour = ink),
        plot.title.position = "plot", plot.caption.position = "plot",
        plot.margin = margin(14, 22, 10, 14))
agg_png("analysis/givewell-forecasts/output/01-optimism-by-type.png", width = 1050, height = 560, res = 110, background = surface)
print(p); invisible(dev.off())
cat("Wrote 01-optimism-by-type.png\n")
