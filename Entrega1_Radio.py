#paquetes
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import curve_fit
from matplotlib.ticker import MaxNLocator

#importo los datos
data11 = fits.getdata('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote11_crab.fits')
data13 = fits.getdata('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote13_crab.fits')
data17 = fits.getdata('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote17_crab.fits')
data19 = fits.getdata('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote19_crab.fits')

wcs11 = WCS(fits.getheader('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote11_crab.fits'))
wcs13 = WCS(fits.getheader('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote13_crab.fits'))
wcs17 = WCS(fits.getheader('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote17_crab.fits'))
wcs19 = WCS(fits.getheader('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Mapas Tau A QUIJOTE/quijote19_crab.fits'))

metadata = [data11, data13, data17, data19]
metawcs = [wcs11, wcs13, wcs17, wcs19]
nu = np.array([11, 13, 17, 19]) * 1e9 #frecuencias en Hz

#constantes
k = 1.38e-23 
c = 3e8

for data in metadata:
    data *= 1e-3 #Convierto de mK a K


#Defino el centro galáctico y lo paso a coordenadas de píxeles para cada mapa
l0, b0 = 184.6, -5.78
for wcs in metawcs:
    x0, y0 = wcs.world_to_pixel_values(l0, b0)
    Y, X = np.indices(data.shape)
    r = np.sqrt((X - x0)**2 + (Y - y0)**2)



#Defino las FWHM para cada mapa y la escala de pixel
pixscale = 1.5
ang_sol_pix = ((pixscale/60)*(np.pi/180))**2 #angulo solido del pixel en sr
FWHM = np.array([55.4, 55.8, 39.1, 40.5])
FWHM = FWHM/pixscale #FWHM en pixeles
FWHM2 = FWHM * np.sqrt(2) #FWHM2 en pixeles

Sv = [] #lista vacía para llenar a continución
err = [] #lista vacía para llenar a continuación con los errores 
err2 = [] #lista vacía para llenar a continuación con los errores de la fracción fuera de la apertura
for data in metadata:
    if data is data11:
        mask = r <= FWHM[0] #pixeles dentro de la apertura
        mask2 = (r >= FWHM[0]) & (r <= FWHM2[0]) #pixeles en el anillo
        data_sub = data - np.mean(data[mask2]) #sustraemos el fondo
        S_T = np.sum(data_sub[mask]) #suma de las T_b dentro de la apertura
        S = 2*k*(nu[0]**2/c**2)*S_T*ang_sol_pix *1e26 #densidad de flujo en Jy
        Sv.append(S)
        error = 2*k*(nu[0]**2/c**2)*np.std(data_sub[mask]) * ang_sol_pix *1e26 #error en Jy
        err.append(error)
        print(f'Flujo en Jy para {nu[0]/1e9} GHz: {S:.2f} Jy')
        print(f'Error en Jy para {nu[0]/1e9} GHz: {error:.2f} Jy')
        data_norm = data / np.max(data) #normalizo
        #saco el perfil en la línea de y0
        profile = data_norm[int(y0), :]
        x_pix = np.arange(len(profile))
        x_deg = (x_pix - x0) * pixscale / 60
        xfit = np.linspace(min(x_deg), max(x_deg), 500)
        sigma=(FWHM[0]*pixscale/60)/2.355
        gauss = np.exp(-(xfit**2)/(2*sigma**2)) #gaussiana
        gauss = gauss / np.max(gauss) #normalizo
        mask_t = (xfit >= -FWHM[0]*pixscale/60) & (xfit <= FWHM[0]*pixscale/60)
        gauss_out = gauss[~mask_t] #parte de la gaussiana que se queda fuera de la apertura
        S_gauss_out = np.sum(gauss_out)
        frac_out = S_gauss_out / np.sum(gauss) #fraccion que se queda fuera
        print(f'Fracción de flujo fuera de la apertura para {nu[0]/1e9} GHz: {frac_out*100:.4f}%')
        error2 = np.std(gauss_out) / np.sum(gauss) #error en la fracción fuera de la apertura
        print(f'Error en la fracción fuera de la apertura para {nu[0]/1e9} GHz: {error2*100:.4f}%')
        #hago gráficas visuales
        fig = plt.figure(figsize=(12,5.5))

        ax1 = plt.subplot(1,2,1, projection=wcs)
        im = ax1.imshow(data, origin='lower', cmap='jet')
        plt.colorbar(im, ax=ax1, fraction=0.0465, pad=0.02, label="Tb [mK]")
        plt.axhline(y=y0, color='white', linestyle=':', lw=1.5)
        circle_r1 = plt.Circle((x0,y0), FWHM[0], color='red', fill=False, linestyle='-', lw=1.5)
        circle_r2 = plt.Circle((x0,y0), FWHM2[0], color='green', fill=False, linestyle='--', lw=1.5)


        ax1.add_patch(circle_r1)
        ax1.add_patch(circle_r2)

        ax1.set_xlabel("Longitud galáctica (deg)")
        ax1.set_ylabel("Latitud Galáctica (deg)")
        ax1.set_title("Mapa Tau A (QUIJOTE 11 GHz)")
        ax2 = plt.subplot(1,2,2)
        ax2.plot(x_deg, profile, label='Datos')
        ax2.plot(xfit, gauss, color='orange', lw = 1.5, label='Gaussiana')
        ax2.axvline(FWHM[0]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(-FWHM[0]*pixscale/60, linestyle='--', color='r', lw = 1.5)
        ax2.axvline(FWHM2[0]*pixscale/60, linestyle=':', color = 'g', lw = 1.5)
        ax2.axvline(-FWHM2[0]*pixscale/60, linestyle=':', color = 'g', lw = 1.5)
        ax2.set_xlabel("Grados desde el centro (deg)")
        ax2.set_ylabel(r"$P_n(\theta)$")
        ax2.legend(fontsize=9, loc='upper left', frameon=False)
        plt.tight_layout()
        plt.savefig('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Radioastronomía_1_ElenaRuiz/Figuras/TauA_11GHz.pdf') 
        plt.show()
        






    #repito el mismo proceso para el resto de frecuencias
    elif data is data13:
        mask = r <= FWHM[1]
        mask2 = (r >= FWHM[1]) & (r <= FWHM2[1])
        data_sub = data - np.mean(data[mask2])
        S_T = np.sum(data_sub[mask])
        S = 2*k*(nu[1]**2/c**2)*S_T*ang_sol_pix *1e26
        Sv.append(S)
        error = 2*k*(nu[0]**2/c**2)*np.std(data_sub[mask]) * ang_sol_pix *1e26 #error en Jy
        err.append(error)
        print(f'Flujo en Jy para {nu[1]/1e9} GHz: {S:.2f} Jy')
        print(f'Error en Jy para {nu[1]/1e9} GHz: {error:.2f} Jy')
        data_norm = data / np.max(data)
        profile = data_norm[int(y0), :]
        x_pix = np.arange(len(profile))
        x_deg = (x_pix - x0) * pixscale / 60
        xfit = np.linspace(min(x_deg), max(x_deg), 500)
        sigma=(FWHM[1]*pixscale/60)/2.355
        gauss = np.exp(-(xfit**2)/(2*sigma**2))
        gauss = gauss / np.max(gauss)
        mask_t = (xfit >= -FWHM[1]*pixscale/60) & (xfit <= FWHM[1]*pixscale/60)
        gauss_out = gauss[~mask_t]
        S_gauss_out = np.sum(gauss_out)
        frac_out = S_gauss_out / np.sum(gauss)
        print(f'Fracción de flujo fuera de la apertura para {nu[1]/1e9} GHz: {frac_out*100:.4f}%')
        error2 = np.std(gauss_out) / np.sum(gauss) #error en la fracción fuera de la apertura
        print(f'Error en la fracción fuera de la apertura para {nu[0]/1e9} GHz: {error2*100:.4f}%')
        fig = plt.figure(figsize=(12,5.5))

        ax1 = plt.subplot(1,2,1, projection=wcs)
        im = ax1.imshow(data, origin='lower', cmap='jet')
        plt.colorbar(im, ax=ax1, fraction=0.0465, pad=0.02, label="Tb [mK]")
        plt.axhline(y=y0, color='white', linestyle=':', lw=1.5)
        circle_r1 = plt.Circle((x0,y0), FWHM[1], color='red', fill=False, linestyle='-', lw=1.5)
        circle_r2 = plt.Circle((x0,y0), FWHM2[1], color='green', fill=False, linestyle='--', lw=1.5)


        ax1.add_patch(circle_r1)
        ax1.add_patch(circle_r2)

        ax1.set_xlabel("Longitud galáctica (deg)")
        ax1.set_ylabel("Latitud Galáctica (deg)")
        ax1.set_title("Mapa Tau A (QUIJOTE 13 GHz)")
        ax2 = plt.subplot(1,2,2)
        ax2.plot(x_deg, profile, label ='Datos')
        ax2.plot(xfit, gauss, color='orange', lw = 1.5, label='Gaussiana')
        ax2.axvline(FWHM[1]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(-FWHM[1]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(FWHM2[1]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.axvline(-FWHM2[1]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.set_xlabel("Grados desde el centro (deg)")
        ax2.set_ylabel(r"$P_n(\theta)$")
        ax2.legend(fontsize=9, loc='upper left', frameon=False)
        plt.tight_layout()
        plt.savefig('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Radioastronomía_1_ElenaRuiz/Figuras/TauA_13GHz.pdf')
        plt.show()
          




    elif data is data17:
        mask = r <= FWHM[2]
        mask2 = (r >= FWHM[2]) & (r <= FWHM2[2])
        data_sub = data - np.mean(data[mask2])
        S_T = np.sum(data_sub[mask])
        S = 2*k*(nu[2]**2/c**2)*S_T*ang_sol_pix *1e26
        Sv.append(S)
        error = 2*k*(nu[0]**2/c**2)*np.std(data_sub[mask]) * ang_sol_pix *1e26 #error en Jy
        err.append(error)
        print(f'Flujo en Jy para {nu[2]/1e9} GHz: {S:.2f} Jy')
        print(f'Error en Jy para {nu[2]/1e9} GHz: {error:.2f} Jy')
        data_norm = data / np.max(data)
        profile = data_norm[int(y0), :]
        x_pix = np.arange(len(profile))
        x_deg = (x_pix - x0) * pixscale / 60
        xfit = np.linspace(min(x_deg), max(x_deg), 500)
        sigma=(FWHM[2]*pixscale/60)/2.355
        gauss = np.exp(-(xfit**2)/(2*sigma**2))
        gauss = gauss / np.max(gauss)
        mask_t = (xfit >= -FWHM[2]*pixscale/60) & (xfit <= FWHM[2]*pixscale/60)
        gauss_out = gauss[~mask_t]
        S_gauss_out = np.sum(gauss_out)
        frac_out = S_gauss_out / np.sum(gauss)
        print(f'Fracción de flujo fuera de la apertura para {nu[2]/1e9} GHz: {frac_out*100:.4f}%')
        error2 = np.std(gauss_out) / np.sum(gauss) #error en la fracción fuera de la apertura
        print(f'Error en la fracción fuera de la apertura para {nu[0]/1e9} GHz: {error2*100:.4f}%')
        fig = plt.figure(figsize=(12,5.5))

        ax1 = plt.subplot(1,2,1, projection=wcs)
        im = ax1.imshow(data, origin='lower', cmap='jet')
        plt.colorbar(im, ax=ax1, fraction=0.0465, pad=0.02, label="Tb [mK]")
        plt.axhline(y=y0, color='white', linestyle=':', lw=1.5)
        circle_r1 = plt.Circle((x0,y0), FWHM[2], color='red', fill=False, linestyle='-', lw=1.5)
        circle_r2 = plt.Circle((x0,y0), FWHM2[2], color='green', fill=False, linestyle='--', lw=1.5)


        ax1.add_patch(circle_r1)
        ax1.add_patch(circle_r2)

        ax1.set_xlabel("Longitud galáctica (deg)")
        ax1.set_ylabel("Latitud Galáctica (deg)")
        ax1.set_title("Mapa Tau A (QUIJOTE 17 GHz)")
        ax2 = plt.subplot(1,2,2)
        ax2.plot(x_deg, profile, label='Datos')
        ax2.plot(xfit, gauss, color='orange', lw = 1.5, label='Gaussiana')
        ax2.axvline(FWHM[2]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(-FWHM[2]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(FWHM2[2]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.axvline(-FWHM2[2]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.set_xlabel("Grados desde el centro (deg)")
        ax2.set_ylabel(r"$P_n(\theta)$")
        ax2.legend(fontsize=9, loc='upper left', frameon=False)
        plt.tight_layout()
        plt.savefig('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Radioastronomía_1_ElenaRuiz/Figuras/TauA_17GHz.pdf')  
        plt.show()






    elif data is data19:
        mask = r <= FWHM[3]
        mask2 = (r >= FWHM[3]) & (r <= FWHM2[3])
        data_sub = data - np.mean(data[mask2])
        S_T = np.sum(data_sub[mask])
        S = 2*k*(nu[3]**2/c**2)*S_T*ang_sol_pix *1e26 
        Sv.append(S)
        error = 2*k*(nu[0]**2/c**2)*np.std(data_sub[mask]) * ang_sol_pix *1e26 #error en Jy
        err.append(error)
        print(f'Flujo en Jy para {nu[3]/1e9} GHz: {S:.2f} Jy')
        print(f'Error en Jy para {nu[3]/1e9} GHz: {error:.2f} Jy')
        data_norm = data / np.max(data)
        profile = data_norm[int(y0), :]
        x_pix = np.arange(len(profile))
        x_deg = (x_pix - x0) * pixscale / 60
        xfit = np.linspace(min(x_deg), max(x_deg), 500)
        sigma=(FWHM[3]*pixscale/60)/2.355
        gauss = np.exp(-(xfit**2)/(2*sigma**2))
        gauss = gauss / np.max(gauss)
        mask_t = (xfit >= -FWHM[3]*pixscale/60) & (xfit <= FWHM[3]*pixscale/60)
        gauss_out = gauss[~mask_t]
        S_gauss_out = np.sum(gauss_out)
        frac_out = S_gauss_out / np.sum(gauss)
        print(f'Fracción de flujo fuera de la apertura para {nu[3]/1e9} GHz: {frac_out*100:.4f}%')
        error2 = np.std(gauss_out) / np.sum(gauss) #error en la fracción fuera de la apertura
        print(f'Error en la fracción fuera de la apertura para {nu[0]/1e9} GHz: {error2*100:.4f}%')
        fig = plt.figure(figsize=(12,5.5))

        ax1 = plt.subplot(1,2,1, projection=wcs)
        im = ax1.imshow(data, origin='lower', cmap='jet')
        
        plt.colorbar(im, ax=ax1, fraction=0.0465, pad=0.02, label="Tb [mK]")
        plt.axhline(y=y0, color='white', linestyle=':', lw=1.5)
        circle_r1 = plt.Circle((x0,y0), FWHM[3], color='red', fill=False, linestyle='-', lw=1.5)
        circle_r2 = plt.Circle((x0,y0), FWHM2[3], color='green', fill=False, linestyle='--', lw=1.5)


        ax1.add_patch(circle_r1)
        ax1.add_patch(circle_r2)

        ax1.set_xlabel("Longitud galáctica (deg)")
        ax1.set_ylabel("Latitud Galáctica (deg)")
        ax1.set_title("Mapa Tau A (QUIJOTE 19 GHz)")
        ax2 = plt.subplot(1,2,2)
        ax2.plot(x_deg, profile, label='Datos')
        ax2.plot(xfit, gauss, color='orange', lw = 1.5, label='Gaussiana')
        ax2.axvline(FWHM[3]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(-FWHM[3]*pixscale/60, linestyle= '--', color = 'r', lw = 1.5)
        ax2.axvline(FWHM2[3]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.axvline(-FWHM2[3]*pixscale/60, linestyle= ':', color = 'g', lw = 1.5)
        ax2.set_xlabel("Grados desde el centro (deg)")
        ax2.set_ylabel(r"$P_n(\theta)$")
        ax2.legend(fontsize=9, loc='upper left', frameon=False)
        plt.tight_layout()
        plt.savefig('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Radioastronomía_1_ElenaRuiz/Figuras/TauA_19GHz.pdf') 
        plt.show()
        
          

#Ajuste lineal para determinar el índice espectral
n = np.log10(nu/1e9)
s = np.log10(Sv)

def linear_fit(x, a, b):
    return a * x + b

params, covariance = curve_fit(linear_fit, n, s)
a, b = params

errors = np.sqrt(np.diag(covariance))
a_err, b_err = errors

n_fit = np.linspace(min(n), max(n), 500)
s_fit = linear_fit(n_fit, a, b)

#plot del ajuste lineal
fig = plt.figure(figsize=(10,6))
plt.plot(n, s, '.', label='Datos', zorder=1)
plt.plot(n_fit, s_fit, 'r-',label=fr'$\log(S_\nu)=({a:.2f}\pm{a_err:.2f})\log(\nu)+({b:.2f}\pm{b_err:.2f})$', zorder = 0)
plt.xlabel(r'$\log_{10} (\frac{\nu}{\rm GHz})$')
plt.ylabel(r'$\log_{10} (\frac{S_\nu}{\rm Jy}) $')
plt.gca().yaxis.set_major_locator(MaxNLocator(5))
plt.minorticks_on()
plt.legend(fontsize=12, loc='upper right', frameon=True)

plt.tight_layout()
plt.savefig('/Users/elenaruizlaguna/Desktop/Universidad/Máster/1º/2º cuatrimestre/Radioastronomía/Entregable 1/Radioastronomía_1_ElenaRuiz/Figuras/Indice_espectral.pdf')
plt.show()



