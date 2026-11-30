**MINT-21 — Minkowski & Inference Toolkit for 21-cm**

Repositório contendo notebooks e utilitários usados no projeto de doutorado para gerar e analisar mapas de 21 cm (HI). O fluxo principal inclui: gerar campos lognormais de matéria a partir de uma cosmologia, mapear para temperatura de brilho do HI, aplicar foregrounds (ex.: emissão síncrotron galáctica), recuperar o sinal de HI via PCA e comparar estatísticas gaussianas e não-gaussianas (ex.: funcionais de Minkowski).

**Conteúdo**

- **Descrição**: Notebooks para geração de mapas, aplicação de foregrounds, recuperação do sinal e análise estatística.
- **Principais Notebooks**:
  - [HI_maps_generation.ipynb](HI_maps_generation.ipynb)
  - [HI_maps_generation_seeds.ipynb](HI_maps_gene
  ration_seeds.ipynb)
  - [HI_maps_analysis.ipynb](HI_maps_analysis.ipynb)
  - [HI_maps_analysis_seeds.ipynb](HI_maps_analysis_seeds.ipynb)
  - [HI_maps.ipynb](HI_maps.ipynb)

**Estrutura do Repositório**

- **Notebooks (raiz)**: notebooks de geração e análise das simulações.
- **data/**: arquivos HDF5 com cubos de mapas gerados.
  - [data/cube_hi.h5](data/cube_hi.h5)
  - [data/cube_delta.h5](data/cube_delta.h5)
  - [data/cube_delta_hi.h5](data/cube_delta_hi.h5)
  - [data/cube_fg.h5](data/cube_fg.h5)
- **mifeos/**: código auxiliar e módulos Fortran/Python utilizados (biblioteca local, exemplos e utilitários).

**Objetivos do Projeto**

- Gerar mapas de matéria (camadas/cascar) a partir de uma cosmologia prescrita.
- Converter flutuações de matéria em temperatura de brilho do HI (T_b) com evolução em redshift.
- Aplicar modelos de foregrounds (ex.: emissão sincrotron galáctica) e ruído instrumental.
- Recuperar o sinal de HI usando técnicas de separação (PCA, ICA, etc.).
- Comparar estatísticas gaussianas (espectro de potência angular, C_l) com estatísticas não-gaussianas (funcionais de Minkowski e outros) para avaliar informação perdida pela compressão gaussiana.
- Expandir com novos testes e métricas conforme o projeto evolui.

**Como usar (rápido)**

1. Criar ambiente virtual e instalar dependências mínimas:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install glass healpy camb psutil h5py numpy scipy matplotlib jupyterlab
```

2. Abrir Jupyter Lab/Notebook e executar os notebooks na ordem desejada:

```bash
jupyter lab
```

Observação: os arquivos em `data/` são muito grandes e podem não estar incluídos neste repositório. Caso não os tenha, basta executar o notebook [HI_maps_generation.ipynb](HI_maps_generation.ipynb) do início ao fim — ele gera os arquivos HDF5 necessários (salvos em `data/`). Antes de rodar, ajuste os caminhos/variáveis no topo do notebook para apontar para o diretório `data/` do seu sistema. O notebook pode exigir tempo de execução e memória apropriada.

3. Notebooks sugeridos:

- Geração de mapas: [HI_maps_generation.ipynb](HI_maps_generation.ipynb) e [HI_maps_generation_seeds.ipynb](HI_maps_generation_seeds.ipynb)
- Análise: [HI_maps_analysis.ipynb](HI_maps_analysis.ipynb) e [HI_maps_analysis_seeds.ipynb](HI_maps_analysis_seeds.ipynb)

**Formato dos Dados**

- Os mapas são salvos em HDF5 (formato esperável: canais × pixels) para fácil leitura com `h5py`.
- Funções de exemplo para salvar/ler e exportar para FITS estão presentes nos notebooks (veja `salvar_healpix_hdf5` e `salvar_healpix_fits`).

**Dependências Principais**

- `glass` (biblioteca principal do projeto)
- `healpy` (manipulação HEALPix)
- `camb` (cálculos cosmológicos)
- `numpy`, `scipy`, `matplotlib`
- `h5py`, `psutil` (verificação de memória)

**Contribuição**

- Este repositório é uma base de trabalho de pesquisa. Abra uma issue ou envie um patch se quiser propor melhorias, notebooks adicionais ou scripts automatizados.

**Licença e Créditos**

- Ver a licença presente em [mifeos/LICENSE](mifeos/LICENSE) (alguns componentes incluem código Fortran/Python com licença própria).

**Contato**

- Autor: Gabriel Silva Costa — gabriel.scosta@inpe.br

---

Notas: este README será ampliado conforme o projeto avança.
