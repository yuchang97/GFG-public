all_edges = {
    "DentateGyrus.h5ad": [("nIPC", "Neuroblast"), ("Neuroblast", "Granule immature"), ("Granule immature", "Granule mature"),
                 ('OPC', 'OL')],
    "MouseBrain.h5ad": [
        ('RG, Astro, OPC', 'IPC'), ('IPC', 'Subplate'), ('IPC', 'Deeper Layer'), ('IPC', 'Upper Layer'), ('RG, Astro, OPC', 'Ependymal cells')
        ],

    "Pancreas.h5ad": [
        ('Ductal', 'Ngn3 low EP'), ('Ngn3 low EP', 'Ngn3 high EP'), ('Ngn3 high EP', 'Pre-endocrine'), ('Pre-endocrine', 'Alpha'), ('Pre-endocrine', 'Beta'), ('Pre-endocrine', 'Delta'), ('Pre-endocrine', 'Epsilon')
        ],
    "endocrinogenesis_day15.h5ad": [
        ("Ductal", "Pre-endocrine"),
        ("Pre-endocrine", "Ngn3 low EP"),
        ("Ngn3 low EP", "Ngn3 high EP"),
        ("Ngn3 high EP", "Alpha"),
        ("Ngn3 high EP", "Beta"),
        ("Ngn3 high EP", "Delta"),
        ("Ngn3 high EP", "Epsilon")
    ],
    "Hindbrain_GABA_Glio.h5ad": [('Neural stem cells', 'Proliferating VZ progenitors'), ('Proliferating VZ progenitors', 'VZ progenitors'),
                 ('VZ progenitors', 'Differentiating GABA interneurons'), ('VZ progenitors', 'Gliogenic progenitors'),
                 ('Differentiating GABA interneurons', 'GABA interneurons')],
    "erythroid_lineage.h5ad": [
        ('Blood progenitors 1', 'Blood progenitors 2'),
        ('Blood progenitors 2', 'Erythroid1'),
        ('Erythroid1', 'Erythroid2'),
        ('Erythroid2', 'Erythroid3')
    ],
    "organoids.h5ad":  [("Stem cells", "TA cells"), ("Stem cells", "Goblet cells")],
    "retina.h5ad": [('Progenitor', 'Neuroblast'), ('Neuroblast', 'PR'), ('Neuroblast', 'AC/HC'), ('Neuroblast', 'RGC')],
    "reprogramming.h5ad": [('5', '2'), ('5', '8'), ('2', '7'), ('8', '4'), ('7', '6'), ('4', '9'), ('6', '1'),
                 ('9', '8'), ('6', '0'), ('8', '0')],

    # Fetal brain (yhongtao). Tier-level edges over obs['pluripotency_tier']:
    #   high   = neural progenitors / neuroepithelial / neuronal precursors
    #   medium = differentiating / precursor neurons (GABAergic lineage)
    #   low    = mature neurons
    # cycling progenitors and non-neural cells (Fibroblast / Vascular mural / Myeloid)
    # carry NaN tier and are skipped by CBDir.
    "yhongtao_FB.h5ad": [
        ('high', 'medium'),
        ('medium', 'low'),
    ],
    "yhongtao_FB_2k.h5ad": [
        ('high', 'medium'),
        ('medium', 'low'),
    ],
    "yhongtao_FB_2k_30k.h5ad": [
        ('high', 'medium'),
        ('medium', 'low'),
    ],
}


# Fine-grained edges for yhongtao_FB.h5ad (diagnostic).
# Cross-product of (high_celltype x medium_celltype) + (medium_celltype x low_celltype)
# computed against obs['cell_type']. Most pairs will not be kNN-adjacent and CBDir
# will skip them (NaN). The surviving ~handful of pairs reveal which specific
# transitions GFG gets right vs wrong.
PLURIPOTENCY_TIERS = {
    'high': [
        'Anterior neuroepithelial cell',
        'Neural progenitor cell',
        'Neuronal precursor cell',
        'Dorsal telencephalic progenitor cell',
    ],
    'medium': [
        'MGE-derived GABAergic interneuron precursor',
        'SST+ GABAergic interneuron precursor',
        'Developing GABAergic neuron',
    ],
    'low': [
        'CGE-derived GABAergic interneuron',
        'Cajal-Retzius-like cell',
        'Cortical deep-layer excitatory neuron',
        'Cortical deep-layer excitatory projection neuron',
        'Cortical deep-layer projection neuron',
        'Glutamatergic neuron',
        'Glutamatergic projection neuron',
        'RELN+ excitatory neuron-like cell',
        'TAC1+ striatal interneuron',
    ],
    # not in tier ranking, kept for reference
    'cycling': ['Cycling proliferating progenitor'],
    'non_neural': ['Fibroblast', 'Vascular mural cell', 'Myeloid cell'],
}

all_edges["yhongtao_FB_finegrained.h5ad"] = (
    [(u, v) for u in PLURIPOTENCY_TIERS['high']   for v in PLURIPOTENCY_TIERS['medium']]
  + [(u, v) for u in PLURIPOTENCY_TIERS['medium'] for v in PLURIPOTENCY_TIERS['low']]
)
