library(ggplot2)
library(dplyr)

score_data <- read.csv("EDA_data/score_distribution.csv")

p1 <- ggplot(score_data, aes(x = drought_category, fill = drought_category)) +
  geom_bar(color = "black", alpha = 0.8) +
  scale_fill_brewer(palette = "YlOrRd") + 
  labs(
    title = "Distribution of US Drought Categories",
    x = "Drought Level",
    y = "Counts"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave(
  filename = "report/plot/Drought_Categories_Distribution.png", 
  plot = p1, 
  width = 8,
  height = 6,
  dpi = 300
)

func_data <- read.csv("EDA_data/sample_for_R_plot.csv")
func_data$date <- as.Date(func_data$date)
func_data$fips <- as.factor(func_data$fips)

p2 <- ggplot(func_data, aes(x = date, y = T2M_MAX, group = fips, color = fips)) +
  geom_point(alpha = 0.3, size = 1) +
  geom_smooth(method = "loess", se = FALSE, linewidth = 1.2) +
  labs(
    title = "Smoothed Maximum Temperature Trajectories",
    subtitle = "Functional curves for selected counties over 90 days",
    x = "Date",
    y = "Maximum Temperature (T2M_MAX)",
    color = "County (FIPS)"
  ) +
  theme_bw()

ggsave(
  filename = "report/plot/Temperature_Trajectories.png", 
  plot = p2,
  width = 10,
  height = 6,
  dpi = 300
)