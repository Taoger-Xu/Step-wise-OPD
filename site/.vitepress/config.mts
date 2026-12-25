import { defineConfig } from 'vitepress'
export default defineConfig({
  lang: 'zh-CN', title: 'Step-wise OPD', base: '/Step-wise-OPD/',
  description: 'Qwen3-1.7B 工具推理蒸馏与训练排障记录',
  themeConfig: {
    logo:'/logo.svg', search:{provider:'local'},
    nav: [{text:'首页',link:'/'},{text:'算法原理',link:'/method'},{text:'实验结果',link:'/results'},{text:'技术博客',link:'/post'},{text:'运行指南',link:'/guide'},{text:'面试笔记',link:'/interview'}],
    sidebar: [{text:'项目面试',items:[{text:'模拟面试与答题复盘',link:'/interview'}]},{text:'实验记录',items:[{text:'AIME 验证记录',link:'/results'},{text:'方法与论文基线',link:'/method'},{text:'两次中断与三版配置',link:'/post'},{text:'环境、训练与评测',link:'/guide'}]}],
    outline:{label:'本页内容',level:[2,3]}, docFooter:{prev:'上一篇',next:'下一篇'},
    socialLinks:[{icon:'github',link:'https://github.com/Taoger-Xu/Step-wise-OPD'}]
  }
})
