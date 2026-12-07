# -*- coding: utf-8 -*-
"""参考文献表（GB/T 7714 顺序编码制；编号由正文首次引用顺序自动生成）。

所有条目均为可查证的公开发表文献，未使用未核实的来源。
"""

REFS = {
    # ---------- 边缘计算与 NFV/SFC 背景 ----------
    'SHI2017': '施巍松, 孙辉, 曹杰, 等. 边缘计算：万物互联时代新型计算模型[J]. '
               '计算机研究与发展, 2017, 54(5): 907-924.',
    'ETSI2014': 'ETSI. Network functions virtualisation (NFV): Architectural '
                'framework: ETSI GS NFV 002 V1.2.1[S]. Sophia Antipolis: ETSI, 2014.',
    'MIJUMBI2016': 'Mijumbi R, Serrat J, Gorricho J L, et al. Network function '
                   'virtualization: State-of-the-art and research challenges[J]. '
                   'IEEE Communications Surveys & Tutorials, 2016, 18(1): 236-262.',
    'HERRERA2016': 'Herrera J G, Botero J F. Resource allocation in NFV: A '
                   'comprehensive survey[J]. IEEE Transactions on Network and '
                   'Service Management, 2016, 13(3): 518-532.',
    'HANTOUTI2019': 'Hantouti H, Ben-Ameur W, Taleb T, et al. Traffic steering for '
                    'service function chaining[J]. IEEE Communications Surveys & '
                    'Tutorials, 2019, 21(1): 487-507.',
    # ---------- SFC 智能编排 ----------
    'AI2026': '爱因坦, 阮宏玮, 刘翰林, 等. 基于强化学习的服务功能链部署综述[J]. '
              '计算机研究与发展, 2026, 63(2): 505-524.',
    'YU2025': '余艳文. 基于图神经网络的服务功能链智能编排研究[D]. 北京: 北京邮电大学, 2025.',
    'TIAN2025': '田阿勒滕. 智融标识网络边缘服务资源适配关键技术研究[D]. 北京: 北京交通大学, 2025.',
    'NFVDEEP2019': 'Xiao Y, Zhang Q, Liu Z, et al. NFVdeep: Adaptive online service '
                   'function chain deployment with deep reinforcement learning[C]//'
                   'Proceedings of the IEEE/ACM 27th International Symposium on '
                   'Quality of Service (IWQoS). Piscataway: IEEE, 2019: 1-10.',
    'RUSEK2019': 'Rusek K, Suárez-Varela J, Mestres A, et al. Unveiling the potential '
                 'of graph neural networks for network modeling and optimization in '
                 'SDN[C]//Proceedings of the 2019 ACM Symposium on SDN Research '
                 '(SOSR). New York: ACM, 2019: 140-151.',
    'ALMASAN2022': 'Almasan P, Suárez-Varela J, Badia-Sampera A, et al. Deep '
                   'reinforcement learning meets graph neural networks: Exploring a '
                   'routing optimization use case[J]. Computer Communications, 2022, '
                   '196: 184-194.',
    'LIU2024SFC': 'Liu Y, Zhang J. Service function chain embedding meets machine '
                  'learning: Deep reinforcement learning approach[J]. IEEE '
                  'Transactions on Network and Service Management, 2024, 21(3): '
                  '3465-3481.',
    'ZHOU2025SFC': 'Zhou C, Zhao B, Tang F, et al. Dynamic multi-objective service '
                   'function chain placement based on deep reinforcement learning[J]. '
                   'IEEE Transactions on Network and Service Management, 2025, 22(1): '
                   '15-29.',
    'HUANG2024FED': 'Huang H, Tian J, Min G, et al. Parallel placement of virtualized '
                    'network functions via federated deep reinforcement learning[J]. '
                    'IEEE/ACM Transactions on Networking, 2024, 32(4): 2936-2949.',
    # ---------- 深度强化学习与深度学习基础 ----------
    'DQN2015': 'Mnih V, Kavukcuoglu K, Silver D, et al. Human-level control through '
               'deep reinforcement learning[J]. Nature, 2015, 518(7540): 529-533.',
    'PPO2017': 'Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization '
               'algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.',
    'DDQN2016': 'van Hasselt H, Guez A, Silver D. Deep reinforcement learning with '
                'double Q-learning[C]//Proceedings of the AAAI Conference on '
                'Artificial Intelligence. 2016, 30(1): 2094-2100.',
    'LSTM1997': 'Hochreiter S, Schmidhuber J. Long short-term memory[J]. Neural '
                'Computation, 1997, 9(8): 1735-1780.',
    'GRU2014': 'Cho K, van Merriënboer B, Gulcehre C, et al. Learning phrase '
               'representations using RNN encoder-decoder for statistical machine '
               'translation[C]//Proceedings of the 2014 Conference on Empirical '
               'Methods in Natural Language Processing (EMNLP). 2014: 1724-1734.',
    'ATTN2017': 'Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//'
                'Advances in Neural Information Processing Systems 30 (NeurIPS). '
                '2017: 5998-6008.',
    'GCN2017': 'Kipf T N, Welling M. Semi-supervised classification with graph '
               'convolutional networks[C]//International Conference on Learning '
               'Representations (ICLR). 2017.',
    'DRL_RES2016': 'Mao H, Alizadeh M, Menache I, et al. Resource management with '
                   'deep reinforcement learning[C]//Proceedings of the 15th ACM '
                   'Workshop on Hot Topics in Networks (HotNets). 2016: 50-56.',
    'XU2018': 'Xu Z, Tang J, Yin C, et al. Experience-driven networking: A deep '
              'reinforcement learning based approach[C]//Proceedings of IEEE INFOCOM. '
              '2018: 1871-1879.',
    # ---------- 主动式调度与负载预测 ----------
    'ROY2011': 'Roy N, Dubey A, Gokhale A. Efficient autoscaling in the cloud using '
               'predictive models for workload forecasting[C]//Proceedings of the '
               'IEEE 4th International Conference on Cloud Computing (CLOUD). '
               'Piscataway: IEEE, 2011: 500-507.',
    'CALHEIROS2015': 'Calheiros R N, Masoumi E, Ranjan R, et al. Workload prediction '
                     'using ARIMA model and its impact on cloud applications\' QoS[J]. '
                     'IEEE Transactions on Cloud Computing, 2015, 3(4): 449-458.',
    'MIJUMBI2017': 'Mijumbi R, Hasija S, Davy S, et al. Topology-aware prediction of '
                   'virtual network function resource requirements[J]. IEEE '
                   'Transactions on Network and Service Management, 2017, 14(1): '
                   '106-120.',
    'ZHANG2023WL': 'Zhang L, Xie Y, Jin M, et al. A novel hybrid model for Docker '
                   'container workload prediction[J]. IEEE Transactions on Network '
                   'and Service Management, 2023, 20(3): 2726-2743.',
    'WU2024WL': 'Wu Y, Liu J, Wang C, et al. Graph transformer and LSTM attention '
                'for VNF multi-step workload prediction in SFC[J]. IEEE '
                'Transactions on Network and Service Management, 2024, 21(4): '
                '4480-4493.',
    'HUANG2023PRED': 'Huang H, Li Z, Tian J, et al. Accurate prediction of required '
                     'virtual resources via deep reinforcement learning[J]. '
                     'IEEE/ACM Transactions on Networking, 2023, 31(2): 920-933.',
    'MOHAMAD2024': 'Mohamad A, Hassanein H S. Preemptive prediction-based placement '
                   'of time-critical SFCs with VNF sharing at the edge[J]. IEEE '
                   'Transactions on Network and Service Management, 2024, 21(5): '
                   '4949-4961.',
    'ZHANG2025ROB': 'Zhang C, Sato T, Oki E. Robust deployment model for '
                    'parallelized service function chains against uncertain traffic '
                    'arrival rates[J]. IEEE Transactions on Network and Service '
                    'Management, 2025, 22(2): 2156-2180.',
    'ZHANG2026ELAS': 'Zhang L, Xu C, Huang Y, et al. Elastic scaling for '
                     'microservices in cloud-edge collaborative environments: A '
                     'workload prediction-driven approach[J]. IEEE Transactions on '
                     'Network and Service Management, 2026, 23: 4880-4894.',
    'SUN2025': 'Sun H, Qian Z, Zhu A, et al. Adaptive scheduling of online inference '
               'pipelines at the edge: A post-hoc request-oriented approach[J]. '
               'Journal of Systems Architecture, 2025, 169: 103597.',
    'SINGH2025': 'Singh S, Narayan D G, Mujawar S, et al. ILP optimized LSTM-based '
                 'autoscaling and scheduling of containers in edge-cloud '
                 'environment[J]. Journal of Telecommunications and Information '
                 'Technology, 2025, 100(2): 56-68.',
    # ---------- 不确定性量化 ----------
    'GAL2016': 'Gal Y, Ghahramani Z. Dropout as a Bayesian approximation: '
               'Representing model uncertainty in deep learning[C]//Proceedings of '
               'the 33rd International Conference on Machine Learning (ICML). 2016: '
               '1050-1059.',
    'LAKSH2017': 'Lakshminarayanan B, Pritzel A, Blundell C. Simple and scalable '
                 'predictive uncertainty estimation using deep ensembles[C]//'
                 'Advances in Neural Information Processing Systems 30 (NeurIPS). '
                 '2017: 6402-6413.',
    'ABDAR2021': 'Abdar M, Pourpanah F, Hussain S, et al. A review of uncertainty '
                 'quantification in deep learning: Techniques, applications and '
                 'challenges[J]. Information Fusion, 2021, 76: 243-297.',
    # ---------- 不确定性与安全强化学习（近期工作） ----------
    'NAGIB2024': 'Nagib A M, Abou-Zeid H, Hassanein H S. Safe and accelerated deep '
                 'reinforcement learning-based O-RAN slicing: A hybrid transfer '
                 'learning approach[J]. IEEE Journal on Selected Areas in '
                 'Communications, 2024, 42(2): 310-325.',
    'ZANGOOEI2024': 'Zangooei M, Golkarifard M, Rouili M, et al. Flexible RAN slicing '
                    'in open RAN with constrained multi-agent reinforcement '
                    'learning[J]. IEEE Journal on Selected Areas in Communications, '
                    '2024, 42(2): 280-294.',
    # ---------- 综述（近期） ----------
    'EBRAHIMI2024': 'Ebrahimi S, Bouali F, Haas O C L. Resource management from '
                    'single-domain 5G to end-to-end 6G network slicing: A survey[J]. '
                    'IEEE Communications Surveys & Tutorials, 2024, 26(4): '
                    '2836-2866.',
}
