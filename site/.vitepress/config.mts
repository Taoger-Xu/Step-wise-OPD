import { defineConfig } from 'vitepress'
export default defineConfig({
  lang: 'zh-CN', title: 'Step-wise OPD', base: '/Step-wise-OPD/',
  description: 'Qwen3-1.7B 工具推理蒸馏复现与训练排障记录',
  themeConfig: {
    nav: [{text:'实验首页',link:'/'},{text:'复现手记',link:'/post'},{text:'运行指南',link:'/guide'}],
    sidebar: [{text:'实验记录',items:[{text:'方法与论文基线',link:'/method'},{text:'两次中断与三版配置',link:'/post'},{text:'环境、训练与评测',link:'/guide'}]}],
    outline:{label:'本页内容',level:[2,3]}, docFooter:{prev:'上一篇',next:'下一篇'},
    socialLinks:[{icon:'github',link:'https://github.com/Taoger-Xu/Step-wise-OPD'}]
  }
})
