from common import PARAMS, folder

def build(name,ds,device,corpus,args):
    if name.startswith('RPG'):
        from paper_rpg import PaperRPG
        return PaperRPG(name,ds,device,corpus,args).to(device)
    from extra_baselines import create
    return create(name,ds,device,corpus,args)
