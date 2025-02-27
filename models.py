import pyscf
from pyscf import gto

def get_model(molecule, basis, r, dist=10.0, verbose=0):
    mol = gto.Mole()
    
    if molecule == 'h2':
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['H', ( 0., 0.    , r  )]
        ]

    elif molecule == 'h2+':
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['H', ( 0., 0.    , r  )]
        ]
        mol.charge = 1
        mol.spin = 1

    elif molecule == 'he2+':
        mol.atom = [
            ['He', ( 0., 0.    , 0. )],
            ['He', ( 0., 0.    , r  )]
        ]
        mol.charge = 1
        mol.spin = 1

    elif molecule == 'he2':
        mol.atom = [
            ['He', ( 0., 0.    , 0. )],
            ['He', ( 0., 0.    , r  )]
        ]

    elif molecule == 'h2h2':
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['H', ( 0., 0.    , r  )],
            ['H', ( dist, 0.    , 0. )],
            ['H', ( dist, 0.    , r  )],            
        ]
 
    elif molecule == 'h4':
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['H', ( 0., 0.    , r  )],
            ['H', ( 0., 0.    , 2*r )],
            ['H', ( 0., 0.    , 3*r )]
        ]

    elif molecule == 'h3+':
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['H', ( 0., 0.    , r  )],
            ['H', ( 0., 0.    , 2*r )]]
        mol.charge = 1
        
    elif molecule == 'lih':        
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['Li', ( 0., 0.    , r )]
            ]

    elif molecule == 'li2':        
        mol.atom = [
            ['Li', ( 0., 0.    , 0. )],
            ['Li', ( 0., 0.    , r )]
            ]

    elif molecule == 'hf':
        # This model is like an impurity model: there is no virtual orbitals!
        mol.atom = [
            ['H', ( 0., 0.    , 0. )],
            ['F', ( 0., 0.    , r )]
            ]

    elif molecule == 'n2':
        mol.atom = [
            ['N', ( 0., 0.    , 0. )],
            ['N', ( 0., 0.    , r )]
            ]

    elif molecule == 'h2o':
        mol.atom = [
            ['O',          0.00000,        0.00000,        0.11779],
            ['H',          0.00000,        0.75545,       -0.47116],
            ['H',          0.00000,       -0.75545,       -0.47116]
        ]
        
    else: 
        print("error: no such molecule!")
        return 0
        
    mol.basis = basis
    mol.symmetry = True
    mol.verbose = verbose
    mol.build()
    return mol