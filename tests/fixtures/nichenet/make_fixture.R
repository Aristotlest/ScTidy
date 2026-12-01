# Write the synthetic NicheNet prior CSVs (make_fixture.py) as .rds files laid
# out like the published Zenodo 7074291 objects. Synthetic data only.
suppressMessages(library(tibble))
m <- as.matrix(read.csv("ligand_target_matrix.csv", row.names = 1, check.names = FALSE))
storage.mode(m) <- "double"
saveRDS(m, "synthetic_ligand_target_matrix.rds")
lr <- as_tibble(read.csv("lr_network.csv", check.names = FALSE, stringsAsFactors = FALSE))
saveRDS(lr, "synthetic_lr_network.rds")
sig <- as_tibble(read.csv("lr_sig.csv", check.names = FALSE, stringsAsFactors = FALSE))
gr <- tibble(from = c("G010", "G011", "L01"), to = c("G011", "G012", "G001"),
             weight = c(0.25, 0.125, 1.5))
saveRDS(list(lr_sig = sig, gr = gr), "synthetic_weighted_networks.rds")
