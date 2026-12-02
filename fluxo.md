```mermaid
flowchart TD
    A["Imagem da placa ou tile de alta resolução"] --> B["Pré-processamento<br/>Normalização e ajuste de tamanho"]
    B --> C["Backbone CNN<br/>Extração de características espaciais"]
    C --> D["Neck multiescala<br/>Combinação de detalhes e contexto"]
    D --> E["Mapa de features fino"]
    D --> F["Mapa de features intermediário"]
    D --> G["Mapa de features grosso"]
    E --> H["Cabeça de detecção por posição<br/>MLPs compartilhadas"]
    F --> H
    G --> H
    H --> I["Escores das classes"]
    H --> J["Coordenadas das caixas"]
    I --> K["Decodificação + filtro de confiança"]
    J --> K
    K --> L["NMS por classe<br/>e união dos resultados de tiles"]
    L --> M["Lista variável de defeitos<br/>caixa, classe e confiança"]
```
